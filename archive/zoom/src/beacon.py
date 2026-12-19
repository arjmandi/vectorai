"""Observation boundary and replay of five services. All passage indices are local ranks."""

from dataclasses import dataclass

import numpy as np

from .channel import COST
from .opportunity import fees
from .pointer import votes
from .rank_forecast import opening

FIELDS = ("prior", "head", "lengths", "question", "lead", "initial", "last", "starts", "ends")
RULES = {"weight": 2.0, "bonus": 0.15}
LIMIT = 8


def require(value, reason):
    if not value:
        raise ValueError(reason)


def finite_integer(x):
    return np.isfinite(x).all() and (x == np.floor(x)).all()


def observation(items):
    """Make an explicit allowlist at the reader boundary. Reject unexpected fields."""
    require(set(items) == set(FIELDS), "Unexpected or missing observation")
    y = {k: np.asarray(items[k]) for k in FIELDS}
    size = len(y["question"])
    require(size > 0, "No questions")
    for k, t in y.items():
        shape = (
            (size,)
            if k in ("lead", "question")
            else (size, LIMIT, 6)
            if k == "head"
            else (size, LIMIT)
        )
        require(
            t.shape == shape and t.dtype.kind in "iuf" and np.isfinite(t).all(),
            "Wrong shape or value for " + k,
        )
        if k not in ("prior", "head"):
            require(finite_integer(t) and t.min() >= 0, "Negative or fractional " + k)
    p = y["prior"]
    x = y["head"]
    require(
        y["question"].min() > 0
        and y["question"].max() <= 380
        and y["lengths"].min() > 0
        and (y["ends"] > y["starts"]).all(),
        "Invalid intervals",
    )
    require(
        finite_integer(x[:, :, :2])
        and (x[:, :, 0] >= 0).all()
        and (x[:, :, 1] > x[:, :, 0]).all()
        and (x[:, :, 1] <= y["lengths"]).all(),
        "Invalid pointer",
    )
    require((np.diff(p, axis=1) <= 1e-6).all(), "Not a ranked list")
    return y


def visible_only(obj):
    return observation({k: obj[k] for k in FIELDS})


def full_fees(y):
    return fees(y["lengths"], y["question"])[:, :, -1]


def validate_paid(y, raw):
    """Use the archive format from experiments.value_data, with one full reply per candidate."""
    require(raw.shape == (*y["prior"].shape, 7) and np.isfinite(raw).all(), "Bad paid table")
    require(
        finite_integer(raw[:, :, :2])
        and (raw[:, :, 1] > raw[:, :, 0]).all()
        and raw[:, :, 0].min() >= 0,
        "Bad paid offsets",
    )
    require(np.array_equal(raw[:, :, 6], full_fees(y)), "Bad wrapped prices")
    return raw


def locate(y):
    return votes(y["prior"], y["head"], **RULES)[0]


def strength(y, raw):
    validate_paid(y, raw)
    return y["prior"].astype(float) + 1.5 * (
        raw[:, :, 2].astype(float) - 0.5 * raw[:, :, 3].astype(float)
    )


def picks(y, raw):
    value = strength(y, raw)
    return np.column_stack([locate(y), *(np.argmax(value[:, :k], axis=1) for k in COST[1:])])


def coordinate_table(y, raw):
    rank = picks(y, raw)
    n = len(rank)
    i = np.arange(n)
    out = np.empty((n, len(COST), 3), dtype=np.int64)
    out[:, :, 0] = rank
    out[:, 0, 1] = y["starts"][i, rank[:, 0]]
    out[:, 0, 2] = y["ends"][i, rank[:, 0]]
    out[:, 1:, 1:] = raw[i[:, None], rank[:, 1:], :2]
    return out


def agreement(y, raw):
    z = coordinate_table(y, raw)
    return np.all(z == z[:, [-1]], axis=2)


def classes(y):
    i = np.arange(len(y["question"]))
    leader = locate(y)
    size = y["ends"][i, leader] - y["starts"][i, leader]
    width = np.searchsorted([4, 12, 24], size, side="left")
    return leader * 4 + width


def input_audit(y, ids, raw, order, old):
    n = len(ids)
    require(
        finite_integer(ids)
        and ids.shape == (n, 8)
        and ids.min() >= 0
        and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(),
        "Invalid documents",
    )
    require(
        order.shape == (n, 2, 8)
        and np.array_equal(np.sort(order[:, 1], axis=1), np.broadcast_to(np.arange(8), (n, 8))),
        "Wrong permutations",
    )
    current = coordinate_table(y, raw)
    require(old.shape == current.shape and finite_integer(old), "Missing archived intervals")
    return dict(
        addresses=int(np.any(ids != order[:, 0], axis=1).sum()),
        priority=int(np.any(opening(y) != order[:, 1], axis=1).sum()),
        **{
            f"changed_{k}": int(np.any(current[:, j] != old[:, j], axis=1).sum())
            for j, k in enumerate(COST)
        },
    )


@dataclass(frozen=True)
class Outcomes:
    f1: np.ndarray
    source: np.ndarray
    late: np.ndarray
    hard: np.ndarray
    article: np.ndarray

    def validate(self):
        n = len(self.f1)
        require(
            self.f1.shape == self.source.shape == (n, len(COST))
            and np.isfinite(self.f1).all()
            and self.f1.min() >= 0
            and self.f1.max() <= 1,
            "Impossible grades",
        )
        require(
            all(a.shape == (n,) for a in (self.late, self.hard, self.article)), "Wrong metadata"
        )
        require(
            all(np.isin(v, [0, 1]).all() for v in (self.source, self.late, self.hard)),
            "Nonbinary grade",
        )
        require(finite_integer(self.article) and self.article.min() >= 0, "Wrong article")
        return self

    def differences(self):
        self.validate()
        f = self.f1.astype(float)
        d = f[:, [-1]] - f
        s = self.source.astype(float)
        return np.stack((d, s[:, [-1]] - s, d * self.late[:, None], d * self.hard[:, None]), axis=2)

    def flags(self):
        unit = np.ones(len(self.article), bool)
        return np.column_stack((unit, unit, self.late, self.hard)).astype(bool)


def profile(y, source):
    require(
        source.shape == y["prior"].shape
        and np.isin(source, [0, 1]).all()
        and np.max(source.sum(1)) <= 1,
        "Wrong correct passages",
    )
    late = source[:, 3:].any(1)
    hard = np.take_along_axis(source, opening(y), axis=1)[:, 3:].any(1)
    return late, hard


def outcomes(y, raw, scores, source, article):
    n = len(raw)
    require(scores.shape == (n, 8, 2) and source.shape == (n, 8), "Wrong grade shape")
    r = picks(y, raw)
    i = np.arange(n)[:, None]
    return Outcomes(
        scores[i, r, np.array([0, 1, 1, 1, 1])], source[i, r], *profile(y, source), article
    ).validate()

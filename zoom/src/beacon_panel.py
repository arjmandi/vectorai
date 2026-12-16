"""Counterfactual scores from identical rows and the five original fixed responses."""

from dataclasses import dataclass

import numpy as np

from .beacon import agreement, full_fees, locate, outcomes, require, strength, validate_paid
from .beacon_field import BITS, POWERS, PREFIX, SIZE


@dataclass(frozen=True)
class Grades:
    article: np.ndarray
    flags: np.ndarray
    f1: np.ndarray
    source: np.ndarray
    equal: np.ndarray
    contains: np.ndarray
    tokens: np.ndarray
    addresses: np.ndarray

    @property
    def n(self):
        return len(self.article)

    def verify(self):
        n = self.n
        require(
            n > 0
            and self.flags.shape == (n, 4)
            and self.flags[:, 0:2].all()
            and self.flags[:, 2:].any(0).all(),
            "Missing subsets",
        )
        require(
            all(
                a.shape == (n, 256) and np.isfinite(a).all()
                for a in (self.f1, self.source, self.equal, self.contains, self.tokens)
            ),
            "Wrong outcomes",
        )
        require(
            self.f1.min() >= 0
            and self.f1.max() <= 1
            and self.source.dtype == bool
            and self.equal.dtype == self.contains.dtype == bool
            and self.tokens.min() >= 0,
            "Bad outcome",
        )
        require(
            self.equal[:, -1].all()
            and self.contains[:, -1].all()
            and not self.contains[:, 0].any()
            and np.array_equal(self.contains[:, 1:], self.equal[:, 1:]),
            "Full winner mismatch",
        )
        return self

    def choose(self, masks, live=False, original=None):
        require(
            masks.shape == (self.n,)
            and masks.dtype.kind in "iu"
            and masks.min() >= 0
            and masks.max() <= 255,
            "Invalid decision",
        )
        i = np.arange(self.n)
        if live:
            require(original is not None and np.isin(masks, PREFIX).all(), "No prefix record")
            action = np.searchsorted(PREFIX, masks)
            f = original.f1[i, action]
            hit = original.source[i, action]
            require(
                np.array_equal(original.f1[:, -1], self.f1[:, -1])
                and np.array_equal(original.source[:, -1], self.source[:, -1])
                and np.array_equal(original.flags(), self.flags),
                "Different full reference",
            )
        else:
            f = self.f1[i, masks]
            hit = self.source[i, masks]
        return dict(
            reads=SIZE[masks],
            tokens=self.tokens[i, masks],
            equal=self.equal[i, masks],
            contains=self.contains[i, masks],
            f1=f,
            source=hit,
            f1_delta=f - self.f1[:, -1],
            source_delta=hit.astype(float) - self.source[:, -1].astype(float),
        )


def build(y, raw, scores, source, article):
    """Reward for every subset. Never pass this object to the policy."""
    n = len(article)
    validate_paid(y, raw)
    marks = outcomes(y, raw, scores, source, article)
    i = np.arange(n)
    v = strength(y, raw)
    best = v.argmax(1)
    # Descending score order with first retrieval rank winning exact ties.
    order = np.argsort(-v, axis=1, kind="stable")
    chosen = np.full((n, 256), -1, dtype=np.int8)
    for k in range(7, -1, -1):
        site = order[:, k]
        chosen = np.where(BITS[:, site].T, site[:, None].astype(np.int8), chosen)
    require(np.all(chosen[:, 1:] >= 0) and np.all(chosen[:, 0] == -1), "Bad set enumeration")
    chosen[:, 0] = locate(y)
    f = scores[i[:, None], chosen, 1].astype(float)
    f[:, 0] = scores[i, chosen[:, 0], 0]
    h = source[i[:, None], chosen].astype(bool)
    hits = (POWERS[best, None] & np.arange(256)) != 0
    exact = hits.copy()
    exact[:, 0] = agreement(y, raw)[:, 0]
    require(
        np.array_equal(f[:, PREFIX], marks.f1)
        and np.array_equal(h[:, PREFIX], marks.source)
        and np.array_equal(exact[:, PREFIX], agreement(y, raw)),
        "Prefix inconsistency",
    )
    total = full_fees(y).astype(np.int32) @ BITS.T.astype(np.int32)
    return Grades(article, marks.flags(), f, h, exact, hits, total, chosen).verify()


def summary(result, flags):
    out = {k: float(v.mean()) for k, v in result.items()}
    for j, key in ((2, "late"), (3, "hard")):
        subset = flags[:, j].astype(bool)
        out[key] = float(result["f1"][subset].mean())
        out[key + "_delta"] = float(result["f1_delta"][subset].mean())
        out[key + "_n"] = int(subset.sum())
    return out


def development(name):
    """Data used for fit and selection. Kept separate from panel loading."""
    if name not in ("tune", "check"):
        raise ValueError("Training archives only")
    from experiments.value_data import get

    from .beacon import visible_only

    inputs, paid, grades = get(name)
    return (
        visible_only(inputs),
        paid[:, :, -1, :7].astype(float),
        grades["grade"][:, :, [0, 4], 1].astype(float),
        grades["source"],
        grades["cluster"],
    )


def result_table(ledger, masks, details=None):
    """Batch score of design policies. No features are computed here."""
    require(
        masks.ndim == 2
        and masks.shape[1] == ledger.n
        and masks.dtype.kind in "iu"
        and masks.min() >= 0
        and masks.max() < 256,
        "Bad actions",
    )
    ii = np.arange(ledger.n)
    f1 = ledger.f1[ii, masks]
    hit = ledger.source[ii, masks]
    diff = f1 - ledger.f1[:, [-1]].T
    source = hit.astype(float) - ledger.source[:, [-1]].T.astype(float)
    result = dict(
        reads=np.mean(SIZE[masks], axis=1),
        tokens=np.mean(ledger.tokens[ii, masks], axis=1),
        f1=f1.mean(1),
        source=hit.mean(1),
        f1_delta=diff.mean(1),
        source_delta=source.mean(1),
        late_delta=diff[:, ledger.flags[:, 2]].mean(1),
        hard_delta=diff[:, ledger.flags[:, 3]].mean(1),
        equal=ledger.equal[ii, masks].mean(1),
    )
    result["worst"] = np.minimum.reduce(
        [result[k + "_delta"] for k in ("f1", "source", "late", "hard")]
    )
    return result

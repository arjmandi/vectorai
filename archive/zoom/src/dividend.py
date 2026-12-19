"""Estimate the value of improving one answer without observing any paid passage."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .gather import pick

QUOTES = ("equilibrium", "step", "main")
LABELS = ("short", "gain", "harm")
RULES = ("hybrid", "short", "gain", "net")
ADDRESSES = ("probability", "locator")


def valid(packet, length):
    u = np.asarray(packet)
    require(
        u.shape == (len(length), 6) and np.isfinite(u).all(),
        "Expected one inexpensive answer per selected question",
    )
    a, b = u[:, :2].T
    require(
        (
            (a >= 0)
            & (a < b)
            & (b <= length)
            & (b - a <= 30)
            & (a == np.floor(a))
            & (b == np.floor(b))
        ).all(),
        "Quotation outside the address",
    )


def address(p, leader, rule):
    require(
        rule in ADDRESSES
        and p.shape == (len(leader), 8)
        and np.isfinite(p).all()
        and (p > 0).all()
        and (p.sum(1) <= 1 + 1e-12).all()
        and leader.dtype.kind in "iu"
        and ((leader >= 0) & (leader < 8)).all(),
        "Changed address estimates",
    )
    return p.argmax(1) if rule == "probability" else leader.copy()


@dataclass(frozen=True)
class Context:
    y: dict
    bag: np.ndarray
    fields: np.ndarray

    @classmethod
    def make(cls, y, bag, raw):
        require(
            bag.shape == (len(y["question"]), 8, 16) and raw.shape == (len(bag), 8, 75),
            "Mismatched reader views",
        )
        return cls(y, bag, pick(raw, "field"))

    def inputs(self, i, j, quote):
        """One selected quote for each distinct question. All other quote scores are out of scope."""
        n = len(i)
        require(
            i.ndim == 1
            and i.shape == j.shape
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and n == len(np.unique(i)) > 0
            and i.min() >= 0
            and i.max() < len(self.bag)
            and j.min() >= 0
            and j.max() < 8,
            "Bad batch",
        )
        y = self.y
        length = y["lengths"][i, j].astype(float)
        valid(quote, length)
        old = y["head"][i, j].astype(float)
        new = np.asarray(quote, float)
        start, stop = new[:, :2].T
        a, b = old[:, :2].T
        size = stop - start
        overlap = np.maximum(0, np.minimum(b, stop) - np.maximum(a, start))
        combined = (b - a) + size - overlap
        p = y["prior"][i].astype(float)
        active = np.arange(n)
        local = p[active, j]
        gap = local - p.max(1)
        w = self.fields[i, j].astype(float)
        strongest = self.fields[i, :, :3].max(1)
        out = np.column_stack(
            (
                new,
                old,
                size,
                b - a,
                start / length,
                stop / length,
                size / length,
                start == a,
                stop == b,
                (start == a) & (stop == b),
                np.abs(a - start),
                np.abs(stop - b),
                overlap / size,
                overlap / (b - a),
                overlap / combined,
                new[:, 2:] - old[:, 2:],
                j,
                length,
                y["question"][i],
                y["lead"][i],
                y["initial"][i, j],
                y["last"][i, j],
                local,
                gap,
                local - p.mean(1),
                self.bag[i, j],
                w,
                w[:, :3] - strongest,
            )
        ).astype(np.float32)
        require(len(out) == n and np.isfinite(out).all(), "Incomplete quotation features")
        return out


def loss(values, rule):
    require(rule in RULES, "No replacement loss")
    if rule in ("short", "gain"):
        r = values[rule]
    else:
        delta = np.maximum(0, values["gain"] - values["harm"])
        r = delta if rule == "net" else 0.5 * (values["gain"] + delta)
    require(
        np.ndim(r) == 1 and np.isfinite(r).all() and ((0 <= r) & (r <= 1)).all(),
        "Invalid opening score",
    )
    return r


def separate(p, w, j):
    """Use exactly the same order of summation in advance and in the conditional policy."""
    n = len(p)
    require(
        p.shape == w.shape == (n, 8)
        and j.shape == (n,)
        and j.dtype.kind in "iu"
        and (j >= 0).all()
        and (j < 8).all()
        and np.isfinite(p).all()
        and np.isfinite(w).all()
        and (p >= 0).all()
        and (p.sum(1) <= 1 + 1e-12).all()
        and (w >= 0).all(),
        "Invalid rank weights",
    )
    full = p * w
    pos = np.arange(n), j
    here = full[pos]
    full[pos] = 0.0
    return full.sum(1), here


def risk(p, w, j, estimate):
    away, here = separate(p, w, j)
    require(
        estimate.shape == j.shape and ((estimate >= 0) & (estimate <= 1)).all(),
        "Invalid opportunity",
    )
    return away + here * estimate


def selective(p, w, j, fee, forecast):
    """Call the predictor only when a cheap answer could actually be returned."""
    require(np.isfinite(fee), "Invalid threshold")
    away, here = separate(p, w, j)
    i = np.flatnonzero(away <= fee)
    if len(i):
        z = forecast(i, j[i])
        require(z.shape == i.shape and ((z >= 0) & (z <= 1)).all(), "Invalid forecast")
        away[i] += here[i] * z
    return away, i


class One:
    """A single-address observation endpoint with an explicit invocation receipt."""

    def __init__(self, lengths, read):
        self.lengths = lengths
        self.read = read
        self.rank = np.full(len(lengths), -1, dtype=np.int8)
        self.packet = np.zeros((len(lengths), 6))

    def __call__(self, i, j):
        require(
            i.shape == j.shape
            and i.ndim == 1
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and len(i) == len(np.unique(i)) > 0
            and i.min() >= 0
            and i.max() < len(self.rank)
            and j.min() >= 0
            and j.max() < 8
            and (self.rank[i] < 0).all(),
            "An opening was used twice or out of range",
        )
        q = self.read(i, j)
        valid(q, self.lengths[i, j])
        self.rank[i] = j
        self.packet[i] = q
        return q

    def audit(self, chosen, billed, route):
        require(
            self.rank.shape == billed.shape == route.shape == chosen.shape
            and np.array_equal(chosen[self.rank >= 0], self.rank[self.rank >= 0])
            and np.array_equal(chosen[billed == 0], route[billed == 0] // 2)
            and (route[billed == 0] % 2 == 0).all()
            and (route[billed != 0] % 2 == 1).all()
            and (self.rank[billed == 0] >= 0).all(),
            "Missing or inconsistent opening observation",
        )

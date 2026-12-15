"""Allocate progressively visible words over independent, ordered reading chains."""

import numpy as np

from .allowance import SCALE, choose
from .native import extension

OPERATORS = ("pooled", "density", "next")


def curve(c, v):
    a, b = np.asarray(c), np.asarray(v, "d")
    if (
        a.ndim != 2
        or b.shape != a.shape
        or not len(a)
        or not a.shape[1]
        or a.dtype.kind not in "ui"
        or a.min() < 1
        or a.max() > 10**6
        or not np.isfinite(b).all()
        or b.max() > 8.0
        or b.min() < -1.0e-10
        or (np.diff(b, axis=1) < -1.0e-10).any()
    ):
        raise ValueError("Check costs and cumulative gains")
    return a.astype("i", copy=False), np.maximum.accumulate(np.maximum(b, 0.0), axis=1)


def path(c, v, lo, hi, kind="pooled", patience=0.0):
    """Return one permutation of the eligible chain suffixes."""
    if kind not in OPERATORS:
        raise ValueError("Invalid comparison")
    cost, value = curve(c, v)
    for a in map(np.asarray, (lo, hi)):
        if (
            a.shape != (len(cost),)
            or a.dtype.kind not in "ui"
            or a.max() > cost.shape[1]
            or a.min() < 0
        ):
            raise ValueError("Invalid boundaries")
    gains = np.diff(value, axis=1, prepend=0.0)
    return extension("allotment").run(cost, gains, lo, hi, patience, OPERATORS.index(kind))


def invoice(depth, amount):
    total = np.pad(np.cumsum(amount, 1), ((0, 0), (1, 0)))
    return np.take_along_axis(total, depth, axis=1)


def bounds(cost, amount, max_words=4096, anchor=0):
    prices = np.asarray(amount)
    if (
        prices.ndim != 1
        or not prices.size
        or prices.dtype.kind not in "ui"
        or prices.min() < 1
        or not (np.diff(prices.astype("d")) > 0).all()
        or not 0 <= anchor <= min(prices[0], max_words)
        or not 1 <= max_words <= 8192
    ):
        raise ValueError("Invalid chain limits")
    caps = prices.astype(np.int64) * len(cost)
    ready = np.cumsum(cost, axis=1)
    lo = (ready <= anchor).sum(1).astype("i")
    hi = (ready <= max_words).sum(1).astype("i")
    return caps, ready, lo, hi


def interleave(c, v, amount, kind="pooled", patience=0.0, max_words=4096, anchor=0):
    """A fixed path across all stops. Patience is per request, in words."""
    cost, value = curve(c, v)
    caps, _, lo, hi = bounds(cost, amount, max_words, anchor)
    pairs, _ = path(cost, value, lo, hi, kind, patience * len(cost))
    who, where = pairs.T
    spent = invoice(lo[:, None], cost).sum()
    pos = np.cumsum(cost[who, where], dtype="i8") + spent
    stops = np.searchsorted(pos, caps, side="right")
    out = lo[:, None] + np.stack([np.bincount(who[:k], minlength=len(cost)) for k in stops], axis=1)
    if (out > hi[:, None]).any() or (invoice(out, cost).sum(0) > caps).any():
        raise ArithmeticError("Overdrawn allotment")
    return out


def solve(c, v, amount, max_words=4096, anchor=0, lock=False, mode="core"):
    """Maximize rounded gains at each cap. Optionally require earlier commitments."""
    cost, value = curve(c, v)
    caps, cs, lo, hi = bounds(cost, amount, max_words, anchor)
    total = np.pad(cs, ((0, 0), (1, 0)))
    rewards = np.pad(np.rint(value * SCALE).astype("i"), ((0, 0), (1, 0)))
    options = np.arange(value.shape[1] + 1)[None, :]
    rows = np.arange(len(cost))
    out = []
    for cap in caps:
        choices = np.maximum(lo[:, None], np.minimum(hi[:, None], options))
        fees = total[rows[:, None], choices] - total[rows, lo, None]
        gains = rewards[rows[:, None], choices] - rewards[rows, lo, None]
        quota = int(cap - total[rows, lo].sum())
        a = choose(gains, fees, quota, mode)
        best = choices[rows, a.actions]
        if total[rows, best].sum() > cap or (best < lo).any() or (best > hi).any():
            raise ArithmeticError("Bad solution")
        out.append(best)
        if lock:
            lo = best
    return np.stack(out, 1)

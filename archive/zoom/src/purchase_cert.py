"""Exact stability of a greedy, skip-if-unaffordable receipt inside a box of offers."""

from dataclasses import dataclass

import numpy as np


def terms(cost, cap):
    a = np.asarray(cost)
    if a.ndim != 1 or not len(a) or a.dtype.kind not in "iu" or (a < 1).any():
        raise ValueError("Check positive integer costs")
    if type(cap) is bool or not isinstance(cap, (int, np.integer)) or not 0 <= cap < 2**62:
        raise ValueError("Check budget")
    if int(a.max()) * len(a) >= 2**62:
        raise ValueError("Total cost overflow")
    return a.astype(np.int64, copy=False)


def fill(rates, cost, cap):
    c = terms(cost, cap)
    x = np.asarray(rates, float)
    if x.shape != c.shape or not np.isfinite(x).all():
        raise ValueError("Check priorities")
    order = np.argsort(-x, kind="stable")
    sums = c[order].cumsum()
    i = np.searchsorted(sums, cap, side="right")
    paid = np.zeros(len(c), bool)
    paid[order[:i]] = True
    left = cap - (sums[i - 1] if i else 0)
    if left:
        after = order[i:]
        for j in after[c[after] <= left]:
            if c[j] <= left:
                left -= c[j]
                paid[j] = True
                if not left:
                    break
    return paid


def conflicts(lo, hi, cost, cap, paid):
    """False everywhere iff this receipt is invariant. Mark both sides of possible reversals."""
    c = terms(cost, cap)
    low, high = np.asarray(lo, float), np.asarray(hi, float)
    s = np.asarray(paid)
    if (
        low.shape != c.shape
        or high.shape != c.shape
        or s.shape != c.shape
        or s.dtype.kind != "b"
        or c[s].sum() > cap
        or (low > high).any()
        or not (np.isfinite(low) & np.isfinite(high)).all()
    ):
        raise ValueError("Check intervals or receipt")
    worst = np.where(s, low, high)
    order = np.argsort(-worst, kind="stable")
    # Ignore all rejected sites and sum only the forced accepted costs.
    forced = np.cumsum((s * c)[order])
    danger = np.zeros(len(c), bool)
    danger[order] = ~s[order] & (forced + c[order] <= cap)
    if not danger.any():
        return danger
    # Total endpoint order is (-score,id,upper-before-lower). Mark accepted sites
    # whose intervals overlap at least one of the threatening rejected intervals.
    flat = np.stack((high, low), axis=1).ravel()
    pos = np.argsort(np.argsort(-flat, kind="stable"))
    a, b = pos[::2], pos[1::2]
    delta = np.zeros(len(pos) + 2, dtype=np.int64)
    np.add.at(delta, a[danger], 1)
    np.add.at(delta, b[danger] + 1, -1)
    cover = delta.cumsum()[:-1] > 0
    prefix = np.r_[0, np.cumsum(cover)]
    return danger | (s & (prefix[b + 1] > prefix[a]))


@dataclass
class Receipt:
    paid: np.ndarray
    opened: np.ndarray
    rounds: int
    original: np.ndarray
    exposed: int


def certify(proposal, lo, hi, prices, cap, exact):
    """Queries are rows. The callback computes all priorities in requested rows only."""
    a = np.asarray(proposal, float)
    low = np.asarray(lo, float).copy()
    high = np.asarray(hi, float).copy()
    c = np.asarray(prices)
    if (
        a.ndim != 2
        or 0 in a.shape
        or low.shape != a.shape
        or high.shape != a.shape
        or c.shape != a.shape
        or not np.isfinite(a).all()
    ):
        raise ValueError("Check offers and prices")
    current = np.clip(a, low, high)
    done = np.zeros(len(a), bool)
    steps = exposed = 0
    while True:
        paid = fill(current.ravel(), c.ravel(), cap)
        if steps == 0:
            initial = paid.reshape(c.shape).copy()
        bad = conflicts(low.ravel(), high.ravel(), c.ravel(), cap, paid).reshape(c.shape)
        if not bad.any():
            return Receipt(paid.reshape(c.shape), done, steps, initial, exposed)
        exposed += int(bad.sum())
        needed = np.flatnonzero((bad & (high > low)).any(1))
        if not len(needed) or done[needed].any():
            raise ArithmeticError("Inconsistent conflict set")
        z = np.asarray(exact(needed), float)
        if (
            z.shape != current[needed].shape
            or not np.isfinite(z).all()
            or (z < low[needed]).any()
            or (z > high[needed]).any()
        ):
            raise ArithmeticError("Exact result outside certified box")
        low[needed] = z
        high[needed] = z
        current[needed] = z
        done[needed] = True
        steps += 1

"""Exact nested, independent and greedy quotations of fixed lengths."""

import operator
from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, check, nested
from .native import extension

ROWS = ("plan", "independent", "grow", "shrink")
QUANTUM = 1 << 30
STEPS = (1, 4, 16)


def exact(x, dtype):
    y = np.asarray(x)
    check(y.dtype.kind in "iu" or not y.size)
    if y.size:
        limits = np.iinfo(dtype)
        check(int(y.min()) >= limits.min and int(y.max()) <= limits.max)
    return np.ascontiguousarray(y, dtype)


def fixed(p, scale=QUANTUM):
    q = np.asarray(p, dtype=float)
    check(q.ndim == 1 and np.isfinite(q).all() and (q >= 0).all() and scale >= 1)
    check(q.sum() * scale + len(q) <= (1 << 52))
    return np.rint(q * scale).astype("i8")


@dataclass(frozen=True)
class Plan:
    start: np.ndarray
    gain: np.ndarray
    work: np.ndarray

    def total(self):
        return self.gain.sum(1)


def solve(spans, weight, n, widths=WIDTHS, step=1, sparse=True):
    n, step = operator.index(n), operator.index(step)
    ranges = exact(spans, "i4")
    if ranges.shape == (0,):
        ranges = ranges.reshape(0, 2)
    w = exact(widths, "i4")
    prices = exact(weight, "i8")
    ans = Plan(*extension("guten_windows").solve(ranges, prices, w, n, step, sparse))
    check(nested(ans.start, n, w)[[0, 2, 3]].all())
    check((ans.start % step == 0).all())
    return ans

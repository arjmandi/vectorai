"""Indistinguishable eighth checks. Exact lower bounds for any prefix policy."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

DELTA = Fraction(1, 20)
CONTRACTS = ("overall", "final", "prefix")


@lru_cache(maxsize=131072)
def cap(n, k):
    """Piecewise linear inverse of the binomial factorial moment bound."""
    if type(n) is not int or n < 0 or type(k) is not int or k < 1:
        raise ValueError("Check count and order")
    if n < k:
        return Fraction(n)
    v = comb(n, k)
    i, j = k - 1, n
    while i + 1 < j:
        r = (i + j) // 2
        if 20 * comb(r, k) <= v:
            i = r
        else:
            j = r
    if not 20 * comb(i, k) <= v < 20 * comb(i + 1, k):
        raise ArithmeticError("Inconsistent moment")
    return i + (DELTA * v - comb(i, k)) / comb(i, k - 1)


@lru_cache(maxsize=10000)
def partition(counts, orders):
    if (
        len(counts) != len(orders)
        or not counts
        or any(type(c) is not int or c < 0 for c in counts)
        or any(type(k) is not int or k < 1 for k in orders)
        or any(q > r for q, r in zip(counts, counts[1:], strict=False))
        or any(q >= r for q, r in zip(orders, orders[1:], strict=False))
    ):
        raise ValueError("Check counts at the ends of the constant-order runs")
    sizes = (0, *counts)
    opt = [Fraction(0)]
    for j, k in enumerate(orders, 1):
        opt.append(min(opt[i] + cap(sizes[j] - sizes[i], k) for i in range(j)))
    return opt[-1]


@dataclass(frozen=True)
class Schedule:
    ends: np.ndarray
    k: tuple

    def charge(self, chosen):
        nums = np.cumsum(chosen)[self.ends]
        return partition(tuple(map(int, nums)), self.k)


def schedule(late, contract, percent=5, separate=False):
    if (
        late.ndim != 1
        or late.dtype != bool
        or not len(late)
        or contract not in CONTRACTS
        or type(percent) is not int
        or percent not in (1, 2, 5, 10)
        or type(separate) is not bool
    ):
        raise ValueError("Check group definition and contract")
    n = len(late)
    j = 1 + np.minimum(n // 100, np.cumsum(late) * percent // (100 if separate else 100 - percent))
    if contract == "overall":
        j[:] = n // 100 + 1
    elif contract == "final":
        j[:] = j[-1]
    ends = np.r_[np.flatnonzero(np.diff(j)), n - 1]
    return Schedule(ends, tuple(map(int, j[ends])))


@dataclass(frozen=True)
class Price:
    a: int
    b: int
    bins: tuple
    good: int
    maximum: int
    lower: Fraction


class Floor:
    def __init__(self, ranks, first, contract, percent=5):
        if (
            ranks.ndim != 1
            or not len(ranks)
            or first.shape != ranks.shape
            or any(t.dtype.kind not in "iu" or t.min() < 1 or t.max() > 8 for t in (ranks, first))
        ):
            raise ValueError("Need winner and first possible offer positions")
        self.ranks = ranks.astype(int)
        self.first = first.astype(int)
        self.late = self.ranks > 4
        self.n = len(first)
        self.h = int(self.late.sum())
        self.base = int(self.first.sum())
        self.contract = contract
        self.percent = percent
        self.all = schedule(self.late, contract, percent)
        self.members = schedule(self.late, contract, percent, True)
        self.memo = {}

    def aggregate(self, chosen):
        if chosen.dtype != bool or chosen.shape != (self.n,):
            raise ValueError("Check selection")
        key = np.packbits(chosen).tobytes()
        if key not in self.memo:
            both = self.all.charge(chosen)
            alone = self.members.charge(chosen & self.late) + self.all.charge(chosen & ~self.late)
            self.memo[key] = min(both, alone)
        return self.memo[key]

    def price(self, a, b):
        if (
            type(a) is not int
            or type(b) is not int
            or min(a, b) < 0
            or a + b > 7
            or (self.contract == "overall" and b)
        ):
            raise ValueError("Check prices")
        w = np.maximum(8 - np.maximum(self.ranks, self.first), 8 - self.first - a - b * self.late)
        bins = tuple(self.aggregate(w >= t) for t in range(1, 8))
        good = a * (self.n // 100) + b * min(self.n // 100, self.h * self.percent // 100)
        bad = a * self.n + b * self.h
        bill = 8 * self.n - sum(bins) - (1 - DELTA) * good - DELTA * bad
        return Price(a, b, bins, good, bad, bill)

    def evaluate(self):
        menu = [
            self.price(a, b)
            for a in range(8)
            for b in range(1 if self.contract == "overall" else 8 - a)
        ]
        winner = max(menu, key=lambda p: p.lower)
        value = max(Fraction(self.base), winner.lower)
        if not self.base <= value <= 8 * self.n:
            raise ArithmeticError("Impossible lower bound")
        return value, winner, menu


def rational(x):
    return f"{x.numerator:#x}/{x.denominator:#x}"

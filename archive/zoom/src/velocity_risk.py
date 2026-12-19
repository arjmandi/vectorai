"""Pay for the accepted fraction of the incoming story, with exact count arithmetic."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import groupby
from math import floor, inf, isfinite, isnan, lcm

import numpy as np


def errors(score, proposed, truth):
    """The strongest possible wrong early answer, before any choice of stopping rule."""
    c = np.asarray(score, float)
    a, z = np.asarray(proposed), np.asarray(truth)
    if c.ndim != 2 or c.shape != a.shape or z.shape != (len(c),) or min(c.shape) < 1:
        raise ValueError("Check possible stops")
    if not np.all(np.isfinite(c)) or not np.isfinite(a).all() or not np.isfinite(z).all():
        raise ValueError("Invalid completed request")
    return np.max(np.where(a != z[:, None], c, -np.inf), axis=1)


@dataclass(frozen=True)
class Tail:
    scores: tuple
    mass: tuple
    scale: int
    budget: int
    count: int

    @classmethod
    def from_stories(cls, stories, alpha):
        risk = Fraction(str(alpha))
        if not 0 < risk < 1:
            raise ValueError("Check risk")
        raw = [tuple(map(float, q)) for q in stories]
        if not raw or any(not v or any(isnan(x) or x == inf for x in v) for v in raw):
            raise ValueError("Invalid calibration group")
        scale = lcm(risk.denominator, *(len(q) for q in raw))
        budget = scale // risk.denominator * risk.numerator * (len(raw) + 1)
        scores = sorted((z, scale // len(q)) for q in raw for z in q if z != -inf)
        mass = [0]
        for _, w in reversed(scores):
            mass.append(mass[-1] + w)
        return cls(tuple(v for v, _ in scores), tuple(reversed(mass)), scale, budget, len(raw))

    def charge(self, minimum):
        if not isfinite(minimum):
            raise ValueError("Only finite confidence values may be released")
        return self.mass[bisect_left(self.scores, minimum)]

    def available(self, n, minimum):
        if type(n) is not int or n < 1:
            raise ValueError("Missing or invalid batch size")
        return min(n, max(0, (self.budget - self.charge(minimum)) * n // self.scale))

    def whole(self, score):
        """Reserve an entire new story at every decision, as in §497."""
        return self.charge(score) + self.scale <= self.budget

    def threshold(self, n, k):
        """The proposed minimum must strictly exceed this value. Includes ties conservatively."""
        if type(k) is not int or type(n) is not int or not 1 <= k <= n:
            raise ValueError("Invalid number of accepted requests")
        if self.budget * n < self.scale * k:
            return inf
        lo, hi = 0, len(self.scores)
        while lo < hi:
            mid = (lo + hi) // 2
            if (self.budget - self.mass[mid]) * n >= self.scale * k:
                hi = mid
            else:
                lo = mid + 1
        return self.scores[lo - 1] if lo else -inf

    def empty_budget(self, n):
        return min(n, (self.budget * n) // self.scale)


@dataclass
class Account:
    tail: Tail
    size: int
    reserve: int = 0

    def __post_init__(self):
        if (
            type(self.size) is not int
            or type(self.reserve) is not int
            or not 0 <= self.reserve <= self.size
            or self.size < 1
        ):
            raise ValueError("Need a known story size")
        self.used = set()
        self.low = inf

    def offer(self, i, score):
        if type(i) is not int or not 0 <= i < self.size or i in self.used or not isfinite(score):
            raise ValueError("Bad proposal")
        low = min(self.low, float(score))
        if max(len(self.used) + 1, self.reserve) > self.tail.available(self.size, low):
            return False
        self.low = low
        self.used.add(i)
        return True


def allocate(tail, scores, savings):
    """Maximum nonnegative integer saving at a single offered depth (THEORY §591)."""
    scores = tuple(map(float, scores))
    costs = tuple(savings)
    n = len(scores)
    if (
        n != len(costs)
        or not n
        or not all(map(isfinite, scores))
        or not all(type(c) is int and c >= 0 for c in costs)
    ):
        raise ValueError("Need finite scores and integral savings")
    ranking = sorted(range(n), key=lambda i: -scores[i])
    chosen = []
    value = 0
    best = (0, 0, inf)
    for score, ids in groupby(ranking, key=scores.__getitem__):
        allowed = tail.available(n, score)
        for i in ids:
            heappush(chosen, (costs[i], -i))
            value += costs[i]
        while len(chosen) > allowed:
            value -= heappop(chosen)[0]
        best = max(best, (value, len(chosen), score))
        if not allowed:
            break
    total, k, minimum = best
    eligible = [i for i in range(n) if scores[i] >= minimum]
    accepted = sorted(eligible, key=lambda i: -costs[i])[:k]
    if total != sum(costs[i] for i in accepted) or (
        k and k > tail.available(n, min(scores[i] for i in accepted))
    ):
        raise ArithmeticError("Capacity or replay error")
    return tuple(sorted(accepted)), total


def stream(tail, confidence, ratio=0):
    """In-order service. Each question can be revisited until its first success."""
    risk = Fraction(str(ratio))
    scores = np.asarray(confidence, float)
    if scores.ndim != 2 or min(scores.shape) < 1 or not 0 <= risk <= 1:
        raise ValueError("Check depth grid and reserve")
    n, steps = scores.shape
    account = Account(tail, n, floor(tail.empty_budget(n) * risk))
    stops = np.full(n, steps, int)
    for i, seq in enumerate(scores):
        for j, c in enumerate(seq):
            if account.offer(i, c):
                stops[i] = j
                break
    return stops


def fixed(tail, confidence):
    scores = np.asarray(confidence, float)
    if scores.ndim != 2 or min(scores.shape) < 1 or not np.isfinite(scores).all():
        raise ValueError("Check scores")
    passable = scores > tail.threshold(1, 1)
    return np.where(passable.any(1), passable.argmax(1), scores.shape[1])

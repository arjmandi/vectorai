"""Nested inspection audits. Exact, finite-population confidence without a score model."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np


def ways(n, k):
    return comb(int(n), int(k)) if 0 <= k <= n else 0


def tail(n, s, bad, allowed):
    """Probability of at most 'allowed' audited members of the fixed 'bad' set."""
    if not (0 <= bad <= n and 0 <= s <= n and allowed >= 0):
        raise ValueError("Check population, audit and target sizes")
    if allowed >= min(bad, s):
        return Fraction(1)
    if s - allowed > n - bad:
        return Fraction(0)
    a, b = min(bad, s), max(bad, s)
    return Fraction(
        sum(ways(b, j) * ways(n - b, a - j) for j in range(allowed + 1)), comb(int(n), int(a))
    )


@dataclass(frozen=True)
class Plan:
    n: int
    misses: int
    allowed: int
    audit: int
    bound: Fraction


@lru_cache(maxsize=256)
def plan(n, misses, allowed=0, alpha=Fraction(1, 20)):
    """Find a minimum sufficient audit by exact integer comparisons."""
    if any(type(x) is not int for x in (n, misses, allowed)) or not (
        n > 0 and 0 <= misses < n and 0 <= allowed < n and 0 < alpha < 1
    ):
        raise ValueError("Invalid absolute failure contract")
    level = Fraction(str(alpha))
    bad = misses + allowed + 1
    if bad > n:
        return Plan(n, misses, allowed, n - misses, Fraction(0))
    left, right = 0, n - misses
    while right - left > 1:
        mid = (left + right) // 2
        if tail(n, mid, bad, allowed) > level:
            left = mid
        else:
            right = mid
    return Plan(n, misses, allowed, right, tail(n, right, bad, allowed))


@lru_cache(maxsize=30)
def position(n, s, allowed):
    """Law of the (allowed+1)th inspected unit in a fixed order, one based."""
    if not (0 <= allowed < s <= n):
        raise ValueError("Invalid order statistic")
    h = np.arange(allowed + 1, n - s + allowed + 1, dtype=float)
    ratio = h / (h - allowed) * (n - h - s + allowed + 1) / (n - h)
    logmass = np.r_[0, np.cumsum(np.log(ratio))]
    y = np.exp(logmass - logmass.max())
    out = np.zeros(n + 1)
    out[allowed + 1 : n - s + allowed + 2] = y / y.sum()
    out.setflags(write=False)
    return out


@lru_cache(maxsize=30)
def cumulative(n, s, allowed):
    if allowed >= s:
        result = np.zeros(n + 1)
    else:
        result = np.minimum(1, np.cumsum(position(n, s, allowed)))
        result[n - s + allowed + 1 :] = 1.0
    result.setflags(write=False)
    return result


def prefix(audited, allowed=0):
    """Get the shortest prefix from the required positions observed in the audit alone."""
    values = np.asarray(audited)
    if (
        values.ndim != 1
        or not len(values)
        or values.dtype.kind not in "iu"
        or values.min() < 0
        or allowed < 0
    ):
        raise ValueError("Invalid revealed lengths")
    k = len(values) - allowed - 1
    return int(np.partition(values, k)[k]) if k >= 0 else 0


@dataclass
class Work:
    paid: np.ndarray
    missing: np.ndarray
    failure: float
    quantiles: np.ndarray


def fail_probability(sorted_, rule):
    """Probability of more than r remaining missed units, allowing arbitrary ties."""
    n, s, d, r = rule.n, rule.audit, rule.allowed, rule.misses
    if n - s <= r:
        return 0.0
    h = r + d + 1
    positive = int(n - np.searchsorted(sorted_, 0, "right"))
    if positive <= r:
        return 0.0
    if d == 0:
        bottom = sorted_[-h]
        count = n - np.searchsorted(sorted_, bottom, "left")
        return float(tail(n, s, count, 0))
    # A bad outcome has a whole descending group prefix with >r unobserved
    # and <=d observed units. Test endpoints on either side of h.
    if positive < h:
        return float(tail(n, s, positive, positive - r - 1))
    value = sorted_[-h]
    a = int(n - np.searchsorted(sorted_, value, "right"))
    b = int(n - np.searchsorted(sorted_, value, "left"))
    if b == h:
        return float(tail(n, s, b, d))
    # Count A: >r unsampled among first a. Add B excluding A: <=d sampled
    # among first b with <=r unsampled among first a.
    numerator = 0
    for i in range(a - r):
        numerator += ways(a, i) * ways(n - a, s - i)
    for i in range(max(a - r, 0), min(a, d) + 1):
        for j in range(min(b - a, d - i) + 1):
            numerator += ways(a, i) * ways(b - a, j) * ways(n - b, s - i - j)
    return float(Fraction(numerator, comb(n, s)))


def cover(last, step, owner, rule):
    """Analytic expectations over all uniform audits. Never use as a serving policy.

    Each purchase has a nonnegative schedule position, with 0 mandatory, and an audit
    owner. Each owner has a last problematic position. Its own audit buys all its sites.
    """
    last, step, owner = map(np.asarray, (last, step, owner))
    n, s, d = rule.n, rule.audit, rule.allowed
    if (
        last.shape != (n,)
        or step.shape != owner.shape
        or not step.size
        or any(x.dtype.kind not in "ui" for x in (last, step, owner))
    ):
        raise ValueError("Invalid schedule arrays")
    if min(last.min(), step.min(), owner.min()) < 0 or last.max() > step.max() or owner.max() >= n:
        raise ValueError("Bad schedule indices")
    sorted_ = np.sort(last)
    if d >= s:
        quantiles = np.zeros(4, dtype="i8")
    else:
        probabilities = cumulative(n, s, d)
        levels = np.array([0.025, 0.5, 0.95, 0.975])
        rank = np.minimum(n, np.searchsorted(probabilities, 1.0 - levels, side="right"))
        quantiles = sorted_[-rank]
    failure = fail_probability(sorted_, rule)
    if failure > float(rule.bound) + 2e-10:
        raise ArithmeticError("Risk bound exceeded")

    def include(positions, who):
        if s == n:
            return np.ones_like(positions, dtype="d")
        # A non-audited owner sees an audit drawn uniformly on the other n-1.
        h = n - np.searchsorted(sorted_, positions, side="left") - (last[who] >= positions)
        if h.min() < 0 or h.max() >= n:
            raise ArithmeticError("Invalid leave-one-out count")
        cond = cumulative(n - 1, s, d)[h]
        return np.where(positions == 0, 1.0, s / n + (1.0 - s / n) * cond)

    paid = include(step, owner)
    missing = 1.0 - include(last, np.arange(n))
    if not (-1e-10 <= missing.min() and missing.max() <= 1.0):
        raise ArithmeticError("Invalid probabilities")
    return Work(paid, missing, failure, quantiles)

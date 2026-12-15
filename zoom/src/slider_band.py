"""Exact simultaneous residual counts after reusing a fixed simple random sample.

A secondary reader may choose *any* threshold on an already frozen inspection order.
Rank all required last positions from latest to earliest. The sample indicators in
this order are a uniform bit string with fixed sum. At a prefix of that string, a
sampled error has already been repaired, reducing the actual number left over.
"""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

from .finite_audit import plan, ways


def _check(n, s, ends):
    if (
        type(n) is not int
        or type(s) is not int
        or not 1 <= s <= n
        or len(ends) > s
        or any(type(x) is not int for x in ends)
        or any(t < d + 1 or t > n or (d and t < ends[d - 1]) for d, t in enumerate(ends))
    ):
        raise ValueError("Check population, audit size and ordered boundary ranks")


def first_hit(n, s, ends):
    """Count all size-s samples having X(t_d) <= d at any specified rank t_d.

    Repeated ranks are permitted. A sample hitting corner d first must contain
    exactly d surveyed units at that corner, even at a repeated rank.
    """
    _check(n, s, ends)
    prefixes = []
    total = 0
    for d, t in enumerate(ends):
        count = comb(t, d)
        for i, size in enumerate(prefixes):
            count -= size * comb(t - ends[i], d - i)
        if count < 0:
            raise ArithmeticError("Invalid first-hit count")
        prefixes.append(count)
        total += count * ways(n - t, s - d)
    return total


def forward_check(n, s, ends):
    """Independent forward path count, discarding paths when they breach."""
    _check(n, s, ends)
    old = [1]
    paid = 0
    for d, t in enumerate(ends):
        while paid < t:
            old = [x + y for x, y in zip([0] + old, old + [0], strict=True)][: s + 1]
            paid += 1
        old[: d + 1] = [0] * (d + 1)
    valid = sum(size * ways(n - paid, s - i) for i, size in enumerate(old))
    return comb(n, s) - valid


@dataclass(frozen=True)
class Band:
    """At d surveyed failures the simultaneous upper bound is limits[d].

    Missing limits get the safe bound N-s. If no number of exceptions is safe
    at the requested cap, the only supplied decision is to finish the job.
    """

    n: int
    audit: int
    limits: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.limits, tuple) or any(
            type(r) is not int
            or r < 0
            or r >= self.n - self.audit
            or (i and r < self.limits[i - 1])
            for i, r in enumerate(self.limits)
        ):
            raise ValueError("Invalid residual counts")
        _check(self.n, self.audit, self.ends)

    @property
    def ends(self):
        return tuple(r + d + 1 for d, r in enumerate(self.limits))

    def upper(self, d):
        if type(d) is not int or d < 0 or d > self.audit:
            raise ValueError("Invalid audited error count")
        return self.limits[d] if d < len(self.limits) else self.n - self.audit

    def exceptions(self, r):
        """Return -1 for a census at a demanding cap. Otherwise allow this many."""
        if type(r) is not int or r < 0 or r > self.n:
            raise ValueError("Invalid residual cap")
        if r >= self.n - self.audit:
            return self.audit
        return bisect_right(self.limits, r) - 1

    def corners(self, groups=None):
        """Round up to the nearest realizable positive deadline group boundary.

        Supply sizes of whole positive groups in decreasing deadline order. Omit
        zero deadlines, which represent questions satisfied by the mandatory work.
        No groups means the worst case of N distinct positive deadlines.
        """
        if groups is None:
            return self.ends
        if any(type(x) is not int or x <= 0 for x in groups) or sum(groups) > self.n:
            raise ValueError("Invalid positive group sizes")
        ends = []
        size = index = 0
        for t in self.ends:
            while size < t:
                if index == len(groups):
                    return tuple(ends)
                size += groups[index]
                index += 1
            ends.append(size)
        return tuple(ends)

    def risk(self, groups=None, verify=False):
        ends = self.corners(groups)
        count = first_hit(self.n, self.audit, ends)
        if verify and count != forward_check(self.n, self.audit, ends):
            raise ArithmeticError("Independent boundary check failed")
        return Fraction(count, comb(self.n, self.audit))


@lru_cache(maxsize=24)
def _tails(n, s, lo, hi, alpha):
    """Negative cumulative counts at r=lo,...,hi, one row per useful d.

    Entry (d,r) counts the samples with more than r unaudited units before
    sampled unit d+1, in descending order of the required positions. Incremental
    exact recurrence avoids thousands of calls to the hypergeometric CDF.
    """
    total = comb(n, s)
    profiles = []
    for d in range(s):
        cumulative = total
        mass = ways(n - d - 1, s - d - 1)
        vals = []
        for r in range(hi + 1):
            cumulative -= mass
            if r >= lo:
                vals.append(-cumulative)
            if r != hi:
                numerator = mass * (r + d + 1) * (n - s - r)
                divisor = (r + 1) * (n - d - 1 - r)
                mass, rest = divmod(numerator, divisor)
                if rest:
                    raise ArithmeticError("Nonintegral rank increment")
        if -vals[-1] > alpha * total:
            break
        profiles.append(tuple(vals))
    return tuple(profiles)


def menu(n, s=None, lo=None, hi=None, alpha=Fraction(1, 20)):
    """Freeze a boundary using population numbers only, before buying anything.

    Balanced local confidence, followed by deterministic discrete improvements.
    No optimality across arbitrary boundary shapes is assumed.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Positive population required")
    lo = n // 100 if lo is None else lo
    hi = n // 20 if hi is None else hi
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi < n:
        raise ValueError("Invalid cap interval")
    alpha = Fraction(str(alpha))
    if not 0 < alpha < 1:
        raise ValueError("Invalid confidence level")
    if s is None:
        s = plan(n, lo, 0, alpha / 2).audit
    _check(n, s, ())
    names = ("isolated", "bonferroni", "allocated", "balanced", "exact", "strict")
    if lo >= n - s:
        return {key: Band(n, s, ()) for key in names}
    hi = min(hi, n - s - 1)
    matrix = _tails(n, s, lo, hi, alpha)
    total = comb(n, s)
    budget = int(alpha * total)
    if not matrix or -matrix[0][0] > budget:
        raise ValueError("Sample too small to anchor at the requested first cap")

    def get(level, anchor):
        limits = []
        for d, row in enumerate(matrix):
            if anchor and not d:
                limits.append(lo)
            else:
                j = bisect_right(row, -level - 1)
                if j == len(row):
                    break
                limits.append(lo + j)
        return Band(n, s, tuple(limits))

    def crossings(b):
        return first_hit(n, s, b.ends)

    isolated = get(budget, False)
    bon = get(int(alpha * total / (hi - lo + 1)), False)
    alloc = get((budget + matrix[0][0]) // max(1, len(matrix) - 1), True)
    candidates = sorted({0, *(-v for row in matrix[1:] for v in row if -v <= budget)})
    first, last = 0, len(candidates)
    while last > first + 1:
        m = (first + last) // 2
        if crossings(get(candidates[m], True)) <= budget:
            first = m
        else:
            last = m
    balance = get(candidates[first], True)
    exact = balance
    while True:
        moves = []
        for d in range(1, min(len(exact.limits) + 1, len(matrix))):
            start = exact.limits[d] if d < len(exact.limits) else hi + 1
            if start <= exact.limits[d - 1]:
                continue
            r = start - 1
            if -matrix[d][r - lo] > budget:
                continue
            new = Band(n, s, exact.limits[:d] + (r,) + exact.limits[d + 1 :])
            count = crossings(new)
            if count <= budget:
                moves.append((count, r, d, new))
        if not moves:
            break
        exact = min(moves)[-1]

    strict = Band(n, s, (lo,))
    out = dict(zip(names, (isolated, bon, alloc, balance, exact, strict), strict=True))
    for label, rule in out.items():
        if label != "isolated" and crossings(rule) > budget:
            raise ArithmeticError("Joint confidence would be violated")
    return out

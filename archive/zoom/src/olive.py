"""Sharp posterior peak conditions for multiset F1 without inspecting every word."""

from fractions import Fraction as Q
from functools import lru_cache
from math import lcm

from .rowan import check

TESTS = ("uniform", "cap", "length", "histogram")


def cap_factor(k):
    check(type(k) is int and k >= 1)
    return Q(1) if k == 1 else Q(4 * k - 2, k + 1)


def length_factor(a, k):
    check(isinstance(a, int) and 1 <= a <= k)
    return Q(2 * a, a + 1) if a == k else Q(4 * a + 2, a + 2)


def gain(a, r, h):
    check(a >= 1 and r >= 1 and h >= 0)
    if h == 0:
        return Q(2 * a, a + r)
    return Q(2 * (2 * a + h) * min(h, r), h * (a + h + r))


@lru_cache(maxsize=128)
def scale(k):
    check(isinstance(k, int) and 1 <= k <= 384)
    return lcm(*range(1, 2 * k + 1))


@lru_cache(maxsize=128)
def coefficients(k, a):
    check(1 <= a <= k)
    d = scale(k) ** 2
    table = []
    for h in range(k - a + 1):
        row = []
        for r in range(1, k + 1):
            x = gain(a, r, h) * d
            check(x.denominator == 1)
            row.append(int(x))
        table.append(tuple(row))
    return d, tuple(table)


def thresholds(a, remaining):
    """Integer masses indexed by nonempty length r=1..K, excluding the proposed bag."""
    k = len(remaining)
    check(1 <= a <= k and all(isinstance(z, int) and z >= 0 for z in remaining))
    d, table = coefficients(k, a)
    bound = [sum(v * w for v, w in zip(row, remaining, strict=True)) for row in table]
    h = max(range(len(bound)), key=bound.__getitem__)
    q = sum(remaining)
    peaks = (4 * q, cap_factor(k) * q, length_factor(a, k) * q, Q(bound[h], d))
    check(all(u >= v for u, v in zip(peaks[:-1], peaks[1:], strict=True)))
    return peaks, h


def decisions(a, p, remaining):
    check(type(p) is int and p >= 0)
    peaks, h = thresholds(a, remaining)
    return tuple(int(p > x) - int(p < x) for x in peaks), h


def extreme(a, b, c, r):
    """Maximal relative gain from a rival of length b with c common occurrences."""
    check(0 <= c <= min(a, b) and min(a, b, r) > 0 and 2 * c < a + b)
    first = min(b - c, r)
    common = min(c, r - first) if b < a else 0
    return (Q(2 * (first + common), b + r) - Q(2 * common, a + r)) * Q(a + b, a + b - 2 * c)


def witness(a, r, h):
    """An explicit pair of bags and the residual outcome attaining the reduced bound."""
    x = (a, 0)
    y = (a, h) if h else (a - 1, 1)
    z = (0, r)

    def f(left, right):
        return Q(
            2 * sum(min(i, j) for i, j in zip(left, right, strict=True)), sum(left) + sum(right)
        )

    return (f(y, z) - f(x, z)) / (1 - f(y, x))

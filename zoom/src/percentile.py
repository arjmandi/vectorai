"""Bound the endpoints of the paired distribution, including finite resampling noise."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .native import extension

G = 100000
TAILS = (1, 3, 117, 119)


def q120(values, p):
    if not values or type(p) is not int or not 0 <= p <= 120:
        raise ValueError("Check order statistic")
    a = sorted(map(Fraction, values))
    i, t = divmod((len(a) - 1) * p, 120)
    return ((120 - t) * a[i] + t * a[min(i + 1, len(a) - 1)]) / 120


@lru_cache(maxsize=256)
def binomial(k, n, p):
    """Integer recurrence for a left tail with rational probability p."""
    if (
        type(k) is not int
        or type(n) is not int
        or n < 0
        or type(p) is not Fraction
        or not 0 <= p <= 1
    ):
        raise ValueError("Check count and rational probability")
    if k < 0:
        return Fraction(0)
    if k >= n or not p:
        return Fraction(1)
    if p == 1:
        return Fraction(0)
    u = p.numerator
    v = p.denominator
    x = (v - u) ** n
    acc = x
    for j in range(1, k + 1):
        x, remainder = divmod(x * (n + 1 - j) * u, j * (v - u))
        if remainder:
            raise ArithmeticError("Noninteger mass")
        acc += x
    if not 0 <= acc <= v**n:
        raise ArithmeticError("Binomial mass overflow")
    return Fraction(acc, v**n)


@dataclass(frozen=True)
class Bounds:
    n: int
    grid: int
    strict: int
    weak: int
    lower: tuple
    upper: tuple

    @property
    def draws(self):
        return self.n**self.n

    def finite(self):
        lo = binomial(83, 10000, Fraction(self.weak, self.draws))
        hi = binomial(84, 10000, Fraction(self.strict, self.draws))
        if lo > hi:
            raise ArithmeticError("Invalid uncertainty")
        return lo, hi


def bounds(values, grid=G):
    n = len(values)
    if not (
        1 <= n <= 19
        and type(grid) is int
        and 1 <= grid <= G
        and all(type(z) is Fraction and -2 <= z <= 2 for z in values)
    ):
        raise ValueError("Check rational paired effects")
    w = [(z * grid).__floor__() for z in values]
    out = extension("percentile").histogram(w)
    total = out["totals"]
    if total != n**n or not 0 <= out["strict"] <= out["weak"] <= total:
        raise ArithmeticError("Not a probability distribution")
    lower = []
    for j, p in enumerate(TAILS):
        a, b = out["ranks"][2 * j : 2 * j + 2]
        t = ((total - 1) * p) % 120
        lower.append(Fraction((120 - t) * a + t * b, 120 * n * grid))
    # Moving every sampled observation by the maximum rounding loss is sufficient.
    slack = max(v - Fraction(m, grid) for v, m in zip(values, w, strict=True))
    upper = [v + slack for v in lower]
    if not 0 <= slack < Fraction(1, grid) or lower != sorted(lower):
        raise ArithmeticError("Inconsistent rounding")
    return Bounds(n, grid, out["strict"], out["weak"], tuple(lower), tuple(upper))


def pooled(values):
    if not values:
        raise ValueError("Missing comparisons")
    return sum(values, Fraction(0)) / len(values)

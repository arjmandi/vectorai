"""Independent product bound and scalar audits for the symmetric two-interval law."""

import math
from functools import lru_cache

import mpmath as mp
import numpy as np
from scipy.special import roots_legendre


def log_bound(m, variation):
    """Infimum of the factor in Proposition 3 of arXiv:2605.05870v4."""
    if type(m) is not int or m < 1 or variation < 0 or not math.isfinite(variation):
        raise ValueError("Check Gaussian order and variation")
    if variation == 0:
        return -math.inf

    def derivative(x):
        return 0.5 * variation * math.sinh(x) - 2 * m - 2 / math.expm1(2 * x)

    a, b = 0.0, 1.0
    while derivative(b) < 0:
        b *= 2
        if b > 256:
            raise ValueError("Out of working range")
    for _ in range(90):
        x = (a + b) / 2
        if derivative(x) > 0:
            b = x
        else:
            a = x
    x = (a + b) / 2
    return (
        math.log(32 / 15)
        - math.log(-math.expm1(-2 * x))
        + variation * math.sinh(x / 2) ** 2
        - 2 * m * x
    )


def two_strips(n, a, m):
    if not (n >= 2 and 0 < a <= 0.5 and m >= 1):
        raise ValueError("Invalid symmetric law")
    if 2 * m >= n:
        return 0.0
    z = (n - 1) * a
    upper = log_bound(m, z)
    lower = (n - 1) * math.log1p(-a) + log_bound(m, z / (1 - a))
    return n * a * math.exp(np.logaddexp(upper, lower))


def sufficient(n, a, tol):
    """Both strips together, per vector. H=2."""
    if not 0 < tol < 1:
        raise ValueError("Check absolute normalized target")
    lo, hi = 0, (n + 1) // 2
    while lo + 1 < hi:
        m = (lo + hi) // 2
        if two_strips(n, a, m) <= 2 * tol:
            hi = m
        else:
            lo = m
    return hi


def true(n, a):
    a = mp.mpf(a)
    return 1 - 2 * (1 - a) ** n + (1 - 2 * a) ** n


def marginal(n, a, t):
    a, t = mp.mpf(a), mp.mpf(t)
    return n * a * ((1 - a * t) ** (n - 1) - (1 - 2 * a + a * t) ** (n - 1))


def supplied(n, a, t, w):
    """Evaluate the scalar derivative on actual rounded nodes and weights."""
    return mp.fsum(mp.mpf(b) * marginal(n, a, x) for x, b in zip(t, w, strict=True))


@lru_cache(maxsize=256)
def _seeds(m):
    return tuple(map(float, roots_legendre(m)[0][::-1]))


def refine(m, x):
    x = mp.mpf(x)
    for _ in range(14):
        y = mp.legendre(m, x)
        derivative = m * (mp.legendre(m - 1, x) - x * y) / (1 - x * x)
        step = y / derivative
        x -= step
        if abs(step) < mp.mpf("1e-54"):
            break
    else:
        raise ArithmeticError("Gaussian root did not converge")
    if abs(mp.legendre(m, x)) > mp.mpf("1e-40"):
        raise ArithmeticError("Gaussian root residual")
    return (1 - x) / 2, 1 / ((1 - x * x) * derivative**2)


def high_gauss(n, a, m):
    """At high order use the monotone exponential envelope for all unseen weights."""
    if not (1 <= m <= 4500 and 0 < a <= 0.5 and 2 <= n <= (1 << 20)):
        raise ValueError("Outside the direct Gaussian check")
    with mp.workdps(75):
        value = mp.mpf(0)
        old = 0
        for j, x in enumerate(_seeds(m)):
            t, w = refine(m, x)
            if not old < t < 1 or not w > 0 or abs(1 - 2 * t - x) > mp.mpf("1e-9"):
                raise ArithmeticError("Lost a Gaussian node")
            old = t
            rest = n * a * mp.exp(-(n - 1) * a * t)
            if rest < mp.mpf("1e-27"):
                return value, j, rest
            value += w * marginal(n, a, t)
        return value, m, mp.mpf(0)


def lower(n):
    """Necessary order for total error <= 1/4 at a=1/4, Section 479."""
    if n < 16:
        raise ValueError("Check number of sites")
    rhs = (n - 1) / 8 / math.log((2 * n / (n - 1)) / (0.75 - 2 * math.exp(-4)))
    return math.ceil((math.sqrt(1 + 4 * rhs) - 1) / 2)

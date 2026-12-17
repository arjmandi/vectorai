"""Integer enclosures and the unavoidable error of a finite reflected reading window."""

from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, nextafter

import numpy as np

from .native import extension

P, Q = 1 << 64, 1 << 41


def conductance(mode):
    if mode not in (2, 3):
        raise ValueError("Constant conductance required")
    return 1 << (22 if mode == 2 else 40)


@lru_cache(maxsize=32)
def root(mode, bits):
    """Floor and ceiling of the smaller root times 2**bits. No rounded square root."""
    c = conductance(mode)
    p = 1 << bits
    a = ((2 * c + 1) * p - isqrt((1 + 4 * c) * p * p) - 1) // (2 * c)
    if not (c * (p - a) ** 2 > p * a and c * (p - a - 1) ** 2 < p * (a + 1)):
        raise ArithmeticError("Unexpected discrete root")
    return a, a + 1


def fractions(mode, pair):
    a, b = root(mode, 64)
    x, y = map(int, pair)
    return max(F(-1), F(x * (P - b), Q * (P + b)) - 1), min(F(1), F(y * (P - a), Q * (P + a)) - 1)


def enclose(mode, pair):
    low, high = fractions(mode, pair)
    if low > high:
        raise ArithmeticError("Reversed bounds")
    mid = float((low + high) / 2)
    err = max(F(mid) - low, high - F(mid))
    return (
        max(-1.0, nextafter(float(low), -np.inf)),
        min(1.0, nextafter(float(high), np.inf)),
        mid,
        nextafter(float(err), np.inf),
    )


def reflected(n, mode, ids, radius):
    lib = extension("strand")
    a, b = root(mode, 64)
    tail = (4 * P * Q + P - b - 1) // (P - b)
    if lib.base(mode) != (a, b, tail) or tail >= P:
        raise ArithmeticError("Wrong fixed point constants")
    v = lib.evaluate(n, mode, ids, radius)
    bound = np.array([enclose(mode, pair) for pair in v])
    count = 1 + np.minimum(radius, ids) + np.minimum(radius, n - 1 - ids)
    return bound, count, v


@lru_cache(maxsize=16384)
def power(mode, k, bits):
    """Outward exponentiation in O(log k). Bounds scaled by p=2**bits."""
    p = 1 << bits
    if k >= bits * (isqrt(conductance(mode)) + 1):
        # rho <= exp(-1/(sqrt(c)+1)), so rho**k < 2**-bits.
        return 0, 1
    if k < 0:
        raise ValueError("Negative power")
    a, b = root(mode, bits)
    lo = hi = p
    while k:
        if k & 1:
            lo, hi = lo * a // p, (hi * b + p - 1) // p
        k >>= 1
        a, b = a * a // p, (b * b + p - 1) // p
    return lo, hi


def unseen(n, mode, j, left, right, bits=144):
    """Enclose the sum of all finite-path Green weights outside [left,right]."""
    if not (0 <= left <= j <= right < n and bits >= 64):
        raise ValueError("Window must cover requested site")
    p, period = 1 << bits, 2 * n
    a, b = root(mode, bits)
    low = high = 0
    for start, end in ((0, left - 1), (right + 1, n - 1)):
        if start > end:
            continue
        for first in (start, period - 1 - end):
            x = (first - j) % period
            y = x + end - start
            if not (0 < x <= y < period):
                raise ArithmeticError("Image includes center")
            for lo, hi in ((x, y), (period - y, period - x)):
                u, v = power(mode, lo, bits)
                w, z = power(mode, hi + 1, bits)
                low += max(0, u - z)
                high += v - w
    c, d = power(mode, period, bits)
    return F(p * low, (p + b) * (p - c)), min(F(1), F(p * high, (p + a) * (p - d)))


def radius_ok(n, mode, j, r, eps):
    for bits in (144, 256, 512):
        low, high = unseen(n, mode, j, max(j - r, 0), min(j + r, n - 1), bits)
        if high <= eps:
            return True
        if low > eps:
            return False
    raise ArithmeticError("Threshold not separated from exact mass")


def minimum(n, mode, j, eps):
    """Least symmetric radius allowing absolute tolerance eps for every completion."""
    n, j, eps = int(n), int(j), F(eps)
    if not (0 <= j < n and 0 < eps <= 1):
        raise ValueError("Check probe or tolerance")
    a, b = -1, max(j, n - j - 1)
    while b - a > 1:
        r = (a + b) // 2
        if radius_ok(n, mode, j, r, eps):
            b = r
        else:
            a = r
    return b

"""Use a small, shared geometric table for one-pass reconstruction in each certified window."""

from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from .native import extension
from .strand import power
from .strata import P, ensure, pair, pow_ratio

B = 256
H = F(1, P)


def floor_power(mode, k):
    lo, hi = power(mode, k, 192)
    ensure(lo >> 96 == hi >> 96)
    return lo >> 96


@lru_cache(maxsize=2)
def table(mode):
    factors = [floor_power(mode, k) for k in range(B + 1)]
    array = np.array([divmod(v, 1 << 64) for v in factors], dtype="u8")
    ensure(array.shape == (B + 1, 2) and min(factors) > P // 2)
    array.flags.writeable = False
    return array, F(1, factors[B - 1] >> 33), F(1, 1 - F(factors[B] + 1, P))


def bounds(K, D, kappa, values, count, mirror):
    if not count:
        return (F(0), F(0)), (F(0), F(0))
    x = F(pair(values[:2]), P)
    y = F(pair(values[2:]), P)
    f = x, x + 2 * K * D + (1 + 2 * K) * kappa * H
    blocks = (count + B - 1) // B
    g = (y, y + 2 * K * D + (1 + 4 * K) * blocks * H) if mirror else (F(0), 2 * K)
    return f, g


def read_blocked(p, both=True):
    n, m, j, u, v = p.n, p.mode, p.j, p.left, p.right
    a, delta, kappa = table(m)
    d0 = pow_ratio(m, 2 * n - 1 - 2 * j)
    d1 = pow_ratio(m, 2 * j + 1)
    h0 = pow_ratio(m, j + 1 + u)
    h1 = pow_ratio(m, 2 * n - 1 - j - v)
    left = h0[1] > H
    right = h1[1] > H
    together = both and abs((j - u) - (v - j)) <= 1 and max(h0[1], h1[1], d0[1], d1[1]) <= H
    edge = floor_power(m, max(j - u, v - j)) if together else 0
    x, y, visited = extension("strata_block").window(
        n, j, u, v, a, left, right, together, *divmod(edge, 1 << 64)
    )
    ensure(visited == p.count)
    s = pow_ratio(m, 1)
    K = F(1, 1 - s[1])
    full = pow_ratio(m, 2 * n)
    if together:
        # Direct powers through the common radius, one separate possible endpoint.
        x0 = F(pair(x[:2]), P)
        rounding = 4 * K * delta + (1 + 4 * K) * (kappa + 1) * H + 3 * H
        images = 2 * K * (d0[1] + d1[1] + (1 + d0[1]) * h0[1] + (1 + d1[1]) * h1[1])
        numerators = [x0, x0 + rounding + images]
    else:
        f0, g0 = bounds(K, delta, kappa, x, j - u + 1, left)
        f1, g1 = bounds(K, delta, kappa, y, v - j, right)
        numerators = []
        for i in (0, 1):
            l0 = (1 + d0[i]) * (f0[i] + h0[i] * g0[i])
            r0 = (1 + d1[i]) * (s[i] * f1[i] + h1[i] * g1[i])
            numerators.append(l0 + r0)
    vals = [
        num * (1 - s[1 - i]) / (1 + s[1 - i]) / (1 - full[i]) for i, num in enumerate(numerators)
    ]
    lo = max(F(-1), vals[0] - 1)
    hi = min(F(1), vals[1] - 1 + 2 * p.upper)
    ensure(lo <= hi)
    return lo, hi, visited, together

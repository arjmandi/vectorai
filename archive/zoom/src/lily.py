"""A signed recurrence for conditional F1 on token occurrences. Integer certificates."""

from collections import Counter
from fractions import Fraction
from math import isqrt, prod

import numpy as np


def raw(x, nodes):
    if x < 1 or not nodes or any(p <= 0 for p in nodes):
        raise ValueError("Positive lengths and pivots required")
    return abs(prod(x - p for p in nodes)), prod(x + p for p in nodes)


def fraction(x, nodes):
    return Fraction(*raw(x, nodes))


def peak(limit, nodes):
    """Exact maximization of |P| through monotonicity on each side of its local maximum."""
    if limit < 1 or not nodes or not all(1 <= p <= limit for p in nodes):
        raise ValueError("Length outside field")
    bounds = [0, *sorted(set(nodes)), limit + 1]
    top = 0
    base = 1
    which = 1
    evaluations = 0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        lo = a + 1
        hi = b - 1
        if lo > hi:
            continue
        while lo < hi:
            m = (lo + hi) // 2
            s, t = raw(m, nodes)
            u, v = raw(m + 1, nodes)
            evaluations += 2
            if s * v >= u * t:
                hi = m
            else:
                lo = m + 1
        s, t = raw(lo, nodes)
        evaluations += 1
        if s * base > top * t:
            top, base, which = s, t, lo
    return which, Fraction(top, base), evaluations


def sequence(limit, max_rank):
    if max_rank < 1 or limit < max_rank:
        raise ValueError("Impossible rank")
    pivots = [isqrt(limit)]
    while len(pivots) <= max_rank:
        address, risk, n = peak(limit, pivots)
        yield tuple(pivots), address, risk, n
        if not risk:
            break
        pivots.append(address)


def rounded_root(power, n):
    if power < 1 or n <= 0:
        raise ValueError("Invalid root")
    top = 1 << ((power.bit_length() + n - 1) // n)
    low = 1
    while low < top:
        x = (low + top) // 2
        if x**n >= power:
            top = x
        else:
            low = x + 1
    return low - int((2 * low - 1) ** n >= power * 2**n)


def spaced(limit, rank, grid):
    if not 1 <= rank <= limit or grid not in ("linear", "log"):
        raise ValueError("Invalid record")
    if rank == 1:
        return (isqrt(limit),)
    out = [1]
    for j in range(1, rank - 1):
        m = rank - 1
        if grid == "linear":
            p = 1 + (2 * j * (limit - 1) + m - 1) // (2 * m)
        else:
            p = rounded_root(limit**j, m)
        out.append(min(limit - (m - j), max(out[-1] + 1, p)))
    return tuple([*out, limit])


def interpolation(limit, nodes):
    """Worst relative error for linearly interpolating 1/(a+b); b ranges from one to infinity."""
    if len(nodes) == 1:
        p = nodes[0]
        if not 1 <= p <= limit:
            raise ValueError("No constant")
        at = max((1, limit), key=lambda t: abs(t - p))
        return at, Fraction(abs(at - p), p + 1)
    if list(nodes) != sorted(set(nodes)) or nodes[0] != 1 or nodes[-1] != limit:
        raise ValueError("Interpolation must cover the whole field")
    best = Fraction()
    where = 1
    for a, b in zip(nodes[:-1], nodes[1:], strict=True):
        x = (a + b) // 2
        v = Fraction((x - a) * (b - x), (1 + a) * (1 + b))
        if v > best:
            best, where = v, x
    return where, best


def components(lengths, pivots, dtype=np.float64):
    x = np.asarray(lengths, dtype=dtype)
    if not pivots or not np.isfinite(x).all() or (x < 1).any() or any(p <= 0 for p in pivots):
        raise ValueError("Positive lengths required")
    a = np.ones_like(x)
    features = []
    for p in pivots:
        t = dtype(p)
        features.append(a * np.sqrt(2 * t) / (x + t))
        a = a * ((x - t) / (x + t))
    return np.stack(features, axis=-1), a


def occurrences(bag):
    seen = Counter()
    for x in bag:
        seen[x] += 1
        yield x, seen[x]


def value(a, b):
    if not a or not b:
        return Fraction(0)
    return Fraction(2 * (Counter(a) & Counter(b)).total(), len(a) + len(b))

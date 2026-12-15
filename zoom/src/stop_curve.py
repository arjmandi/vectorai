"""Optimal stopping over a forest of observations. Prices are per unit purchased."""

from dataclasses import dataclass

import numpy as np


def validate(parent, benefit, work):
    p = np.asarray(parent)
    w = np.asarray(work)
    b = np.asarray(benefit)
    n = len(p)
    if (
        p.ndim != 1
        or p.dtype.kind not in "iu"
        or not n
        or w.shape != (n,)
        or b.shape != (n,)
        or np.any(p >= np.arange(n))
        or np.any(p < -1)
        or not np.isfinite(w.astype(float)).all()
        or not np.isfinite(b.astype(float)).all()
        or np.any(w <= 0)
        or np.any(b < 0)
    ):
        raise ValueError("Parents must precede children and prices must be positive")
    return n, p


def constrain(p, local):
    effective = local.copy()
    for i, k in enumerate(p):
        if k >= 0 and effective[i] > effective[k]:
            effective[i] = effective[k]
    return effective


@dataclass
class Curve:
    local: np.ndarray
    offer: np.ndarray
    pops: int
    operations: int


def solve(parent, benefit, work, exact=False):
    """Price all observation states. Input benefits and costs already include reach masses.

    Each outstanding heap item is a positive part of one affine function in price.
    A leftist max heap gives logarithmic melds. Consume each displaced group only once.
    """
    n, p = validate(parent, benefit, work)
    if exact:
        from fractions import Fraction

        b = list(map(Fraction, np.asarray(benefit).tolist()))
        w = list(map(Fraction, np.asarray(work).tolist()))
    else:
        b = list(map(float, benefit))
        w = list(map(float, work))
    left = [-1] * n
    right = [-1] * n
    rank = [1] * n + [0]
    choice = [-1] * n
    value = [0] * n
    pops = 0
    ops = 0

    def merge(i, j):
        nonlocal ops
        if i < 0:
            return j
        if j < 0:
            return i
        ops += 1
        if value[i] < value[j]:
            i, j = j, i
        right[i] = merge(right[i], j)
        if rank[left[i]] < rank[right[i]]:
            left[i], right[i] = right[i], left[i]
        rank[i] = rank[right[i]] + 1
        return i

    for i in range(n - 1, -1, -1):
        a = choice[i]
        value[i] = b[i] / w[i]
        while a >= 0 and value[a] > value[i]:
            b[i] += b[a]
            w[i] += w[a]
            value[i] = b[i] / w[i]
            pops += 1
            a = merge(left[a], right[a])
        if p[i] >= 0:
            choice[p[i]] = merge(choice[p[i]], merge(i, a))
    local = np.asarray(value)
    return Curve(local, constrain(p, local), pops, ops)


def dynamic(parent, benefit, work, x):
    """Bellman control at a single price. Ties stop."""
    n, p = validate(parent, benefit, work)
    g = np.asarray(benefit) - x * np.asarray(work)
    for i in range(n - 1, -1, -1):
        if p[i] >= 0 and g[i] > 0:
            g[p[i]] += g[i]
    return g, constrain(p, g > 0)


def frontier(parent, benefit, work, points, maximum=None):
    """Simultaneously certify lower and upper thresholds by forward Euler from high price.

    Start at x=maximum, decrease x by h. Each node remembers its first grid crossing.
    The values at the grid are mathematical right-hand decisions in increasing price.
    """
    n, p = validate(parent, benefit, work)
    w = np.asarray(work, float)
    b = np.asarray(benefit, float)
    cap = float(np.max(b / w))
    if maximum is None:
        maximum = max(1.0, cap)
    if (
        maximum < cap
        or not np.isfinite(maximum)
        or maximum <= 0
        or type(points) is not int
        or points < 1
    ):
        raise ValueError("Invalid price range or grid")
    depth = np.zeros(n, "i")
    height = np.zeros(n, "i")
    for i, v in enumerate(p):
        if v >= 0:
            depth[i] = depth[v] + 1
    for i in range(n - 1, -1, -1):
        if p[i] >= 0:
            height[p[i]] = max(height[p[i]], height[i] + 1)
    layers = [np.flatnonzero(depth == k) for k in range(depth.max(), 0, -1)]
    delta = maximum / points
    g = b - w * maximum
    lo = np.zeros(n)
    for j in range(points):
        slope = w.copy()
        for ids in layers:
            active = ids[g[ids] > 0]
            np.add.at(slope, p[active], slope[active])
        fresh = g + delta * slope
        new = (g <= 0) & (fresh > 0)
        lo[new] = maximum - j * delta + g[new] / slope[new]
        g = fresh
    high = np.minimum(maximum, lo + height * delta)
    return constrain(p, lo), constrain(p, high)


def weighted_loss(probability, credit, work, mode):
    """A proper loss for costs normalized so that per-work credit lies in [0,1]."""
    q = np.asarray(probability, float)
    y = np.asarray(credit, float)
    w = np.asarray(work, float)
    if (
        q.shape != y.shape
        or y.shape != w.shape
        or np.any((q < 0) | (q > 1))
        or np.any((w <= 0) | (y < 0) | (y > w))
    ):
        raise ValueError("Check credit and price range")
    if mode == "square":
        return np.sum(w * (q - y / w) ** 2)
    if mode == "log":
        from scipy.special import xlogy

        return -np.sum(xlogy(y, q) + xlogy(w - y, 1 - q))
    raise ValueError("Unknown loss")

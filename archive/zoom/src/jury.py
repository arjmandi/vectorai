"""Integrate pairwise changes. Project by enumerating independent active constraints."""

from functools import lru_cache
from itertools import combinations, permutations

import numpy as np


def potential(g):
    """g[...,i,j] estimates grade(j)-grade(i) on a complete graph."""
    a = np.asarray(g, float)
    if a.ndim < 2 or not a.shape[-1] or a.shape[-1] != a.shape[-2]:
        raise ValueError("Expected complete comparisons")
    if not np.all(np.isfinite(a)) or np.any(np.abs(a + a.swapaxes(-1, -2)) > 1e-12):
        raise ValueError("Expected antisymmetric changes")
    return a.mean(axis=-2)


def changes(x):
    a = np.asarray(x, float)
    return a[..., None, :] - a[..., :, None]


@lru_cache(maxsize=4)
def bases(n):
    if n not in (1, 2, 3, 4):
        raise ValueError("Only one to four answers")
    i, j = np.asarray(list(permutations(range(n), 2)), int).reshape(-1, 2).T
    a = np.eye(n)[i] - np.eye(n)[j]
    out = []
    for k in range(1, n):
        for choices in combinations(range(len(i)), k):
            b = a[list(choices)]
            gram = b @ b.T
            if round(np.linalg.det(gram)) != 0:
                out.append((list(choices), b, np.linalg.inv(gram)))
    return i, j, a, out


def project(values, bounds):
    """Return scores and a primal-dual gap bound in exact arithmetic, up to float rounding.

    bounds[i,j] is the largest possible grade(i)-grade(j). It obeys directed triangles.
    """
    s = np.asarray(values, float)
    d = np.asarray(bounds, float)
    if not s.ndim or not s.shape[-1] or d.shape != (*s.shape, s.shape[-1]):
        raise ValueError("Mismatched values and bounds")
    n = s.shape[-1]
    if not np.all(np.isfinite(s)) or not np.all((d >= 0) & (d <= 1)):
        raise ValueError("Nonfinite or impossible inputs")
    if np.any(np.diagonal(d, axis1=-2, axis2=-1) != 0):
        raise ValueError("Loss must vanish on the diagonal")
    x = s.reshape(-1, n)
    limit = d.reshape(-1, n, n)
    for k in range(n):
        if np.any(limit[:, :, k, None] + limit[:, None, k, :] < limit - 1e-13):
            raise ValueError("Expected a directed distance")
    i, j, a, forest = bases(n)
    v = x.copy()
    price = limit[:, i, j]
    delta = x @ a.T - price
    remain = np.flatnonzero((delta > 0).any(axis=1))
    multiplier = np.zeros_like(delta)
    for active, b, inverse in forest:
        if not len(remain):
            break
        fee = delta[np.ix_(remain, active)] @ inverse
        ok = (fee >= -1e-13).all(axis=1)
        if not ok.any():
            continue
        fee = fee[ok].clip(min=0)
        ids = remain[ok]
        trial = x[ids] - fee @ b
        good = (trial @ a.T <= price[ids] + 1e-12).all(axis=1)
        if not good.any():
            continue
        keep = ids[good]
        v[keep] = trial[good]
        multiplier[np.ix_(keep, active)] = fee[good]
        ok[ok] = good
        remain = remain[~ok]
    if len(remain):
        raise ArithmeticError("No nonnegative active forest")
    # Apply the metric closure and check feasibility again, independent of active-set search.
    y = (v[:, None, :] + limit).min(axis=2)
    slack = price - (y[:, i] - y[:, j])
    stationary = x - multiplier @ a
    gap = 0.5 * ((y - stationary) ** 2).sum(axis=1) + (multiplier * np.abs(slack)).sum(axis=1)
    if (
        np.any(slack < -2e-13)
        or np.any(gap > 1e-10)
        or not np.allclose(y.sum(axis=1), x.sum(axis=1), rtol=0, atol=1e-10)
    ):
        raise ArithmeticError("Invalid projection certificate")
    return y.reshape(s.shape), gap.reshape(s.shape[:-1])


def choose(v, previous=None, cost=0.0):
    """Last maximizer at numerical ties. Optional inertia uses only displayed replies."""
    a = np.asarray(v, float)
    if not a.ndim or a.shape[-1] < 1 or cost < 0 or not np.all(np.isfinite(a)):
        raise ValueError("Invalid scores or price")
    n = a.shape[-1]
    peak = a.max(axis=-1, keepdims=True)
    arg = n - 1 - (a[..., ::-1] >= peak - 1e-8).argmax(axis=-1)
    if previous is None:
        return arg
    prev = np.asarray(previous)
    if prev.shape != arg.shape or not np.all((prev >= 0) & (prev < n - 1)):
        raise ValueError("Previous choice must already have been made")
    gain = peak[..., 0] - np.take_along_axis(a, prev[..., None], axis=-1)[..., 0]
    return np.where(gain > cost + 1e-8, arg, prev)

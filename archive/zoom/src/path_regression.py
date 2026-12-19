"""Exact second moments of an additive score over a three-level compatibility graph."""

import numpy as np
from scipy.special import logsumexp


def conditional(mask, score):
    y = np.where(mask, score[None, :], -np.inf)
    normal = logsumexp(y, 1)
    return np.exp(y - np.where(np.isfinite(normal), normal, 0.0)[:, None]), normal


def moments(graph, units, energy=None, separate=False):
    """E sum and covariance of sum, with one column per observable.

    At each middle option the first and last choices are independent.
    All weights are exponentials of additive vertex values. The separate
    control removes compatibility constraints in both directions.
    """
    x = [np.asarray(z, "d") for z in units]
    if len(x) != 3 or any(
        v.ndim != 2
        or len(v) != n
        or not v.size
        or v.shape[1] != x[0].shape[1]
        or not np.isfinite(v).all()
        for n, v in zip(graph.size, x, strict=True)
    ):
        raise ValueError("Check vertex observations")
    if energy is None:
        energy = [np.zeros(n) for n in graph.size]
    if len(energy) != 3 or any(
        np.shape(e) != (n,) or not np.isfinite(e).all()
        for e, n in zip(energy, graph.size, strict=True)
    ):
        raise ValueError("Check weights")
    a, b, c = x
    before, after = graph.left.T, graph.right
    if separate:
        before = np.ones_like(before)
        after = np.ones_like(after)
    weights, u = conditional(before, np.asarray(energy[0], "d"))
    r, v = conditional(after, np.asarray(energy[2], "d"))
    z = u + v + energy[1]
    p = np.exp(z - logsumexp(z))
    left = weights @ a
    right = r @ c
    center = left + b + right
    avg = p @ center

    def second(x, w):
        return (x.T * w) @ x

    cov = second(center - avg, p)
    cov += second(a, p @ weights) - second(left, p)
    cov += second(c, p @ r) - second(right, p)
    return avg, (cov + cov.T) * 0.5


def gram(graph, features, labs, energy=None, separate=False):
    """One block of coefficients per level, common outcome in the last column."""
    widths = list(map(lambda x: x.shape[1], features))
    blocks = []
    offset = 0
    for x, label, k in zip(features, labs, widths, strict=True):
        v = np.zeros((len(label), 1 + sum(widths)), "d")
        v[:, offset : offset + k] = x
        v[:, -1] = label
        offset += k
        blocks.append(v)
    return moments(graph, blocks, energy, separate)[1]


def ridge(cov, amount):
    g = np.asarray(cov, "d")
    if (
        g.ndim != 2
        or g.shape[0] != g.shape[1]
        or len(g) < 2
        or not np.isfinite(g).all()
        or not np.isfinite(amount)
        or amount <= 0
    ):
        raise ValueError("Positive regularization required")
    x = g[:-1, :-1]
    scale = np.diag(x).clip(min=1.0e-12)
    return np.linalg.solve(x + amount * np.diag(scale), g[:-1, -1])

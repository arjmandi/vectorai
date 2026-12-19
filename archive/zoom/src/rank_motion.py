"""Exact top-k membership under independent finite forecasts and a linear score field."""

import numpy as np

from .native import extension


def crossings(score, prob, slope, interval=True):
    v, n = extension("rank_motion").calculate(score, prob, slope, interval)
    if not interval:
        v = v[:, :, :1]
    if np.min(v) < -1.0e-10 or np.max(v) > 1.0000000001 or np.any(np.diff(v, axis=-1) < -1e-10):
        raise ArithmeticError("Invalid nested membership")
    if np.max(abs(v.sum(1) - np.arange(1, v.shape[1] + 1))) > 1e-8:
        raise ArithmeticError("Top-k sets must have k members")
    return v, n


def observed(scores, slope):
    w = np.asarray(scores, "d")[:, :, None]
    return crossings(w, np.ones_like(w), slope)


def priority(p, head):
    return p + 2.0 * head[:, :, 2]


def mask_for(x, first, cap, groups, minimum=1):
    """Maximize nonnegative expected covered weight. Only insert fixed commitments once."""
    q = np.asarray(x, "d")
    n, m = q.shape
    if (
        not n
        or not (1 <= minimum <= cap <= m)
        or not np.isfinite(q).all()
        or q.min() < 0
        or first.shape != (n,)
        or first.dtype.kind not in "ui"
        or np.min(first) < 0
        or np.max(first) >= m
    ):
        raise ValueError("Check exposure requirements")
    active = np.zeros_like(q, bool)
    prior = np.arange(n)
    active[prior, first] = True
    if minimum > 1:
        pick = np.argsort(np.where(active, np.inf, -q), axis=1, kind="stable")[:, : minimum - 1]
        active[prior[:, None], pick] = True
    visited = np.zeros(n, "i")
    for g in groups:
        if np.asarray(g).dtype.kind not in "iu" or not len(g) or min(g) < 0 or max(g) >= n:
            raise ValueError("Bad queue")
        i, j = np.nonzero(~active[g])
        remaining = int(np.floor(cap * len(g))) - minimum * len(g)
        loc = np.argsort(-q[g[i], j], kind="stable")[:remaining]
        active[g[i[loc]], j[loc]] = True
        assert active[g].sum() == int(np.floor(cap * len(g)))
        np.add.at(visited, g, 1)
    if not (visited == 1).all():
        raise ValueError("Missing or repeated question")
    return active

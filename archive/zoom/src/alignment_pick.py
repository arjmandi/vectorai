"""Exact fractional dynamic program under a single word budget."""

from typing import NamedTuple

import numpy as np

from .native import extension


class Solution(NamedTuple):
    sites: tuple
    words: int
    score: float
    steps: int
    edges: int
    slack: float


def best(
    table, cost, tokens, cap, scale, required=(), allowed=None, additive=False, monotone=False
):
    x = np.asarray(table, "d")
    n = len(x)
    w = np.asarray(cost)
    c = np.asarray(tokens)
    if (
        x.ndim != 3
        or x.shape[1] != x.shape[2]
        or w.shape != (n,)
        or c.shape != (n,)
        or not np.isfinite(x).all()
        or not x.size
        or x.min() < 0
        or n > 63
        or w.dtype.kind not in "ui"
        or w.min() < 1
        or w.max() > 10**6
        or c.dtype.kind not in "ui"
        or c.min() < 0
        or c.max() > 10**6
        or not isinstance(cap, (int, np.integer))
    ):
        raise ValueError("Check surface or costs")
    if monotone and not additive:
        # For z<z' the score increment must increase with the prior cut.
        # Check only cells where both predecessor cuts can reach the left end.
        cross = np.diff(np.diff(x, axis=2), axis=1)
        if np.triu(cross, k=1).min() < -1.0e-10:
            raise ValueError("Need monotone split points")
    marks = np.zeros(n, "i")
    if allowed is not None:
        marks[:] = -1
        for j in allowed:
            if not 0 <= j < n:
                raise ValueError("Invalid address")
            marks[j] = 0
    for j in required:
        if not 0 <= j < n or marks[j] == -1:
            raise ValueError("Impossible constraints")
        marks[j] = 1
    chosen, total, v, rounds, edges, slack = extension("alignment_pick").pick(
        x, w, c, marks, int(cap), float(scale), additive, monotone
    )
    return Solution(tuple(chosen.tolist()), total, 2 * v, rounds, edges, 2 * max(0.0, slack))

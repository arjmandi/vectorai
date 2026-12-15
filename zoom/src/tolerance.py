"""Paired constrained values for a fixed discrete budget and every proposed purchase."""

import numpy as np

from .native import extension

METHODS = (
    "recursive",
    "separate",
    "join",
    "blocked",
    "common",
    "intersection",
    "compact",
    "dominance",
    "split_trimmed",
    "block_trimmed",
    "items_only",
)
FIELDS = ("updates", "joins", "tests", "outside", "forced", "cells")


def solve(cost, utility, cap, m, method):
    v = np.asarray(utility, dtype="d")
    a = np.asarray(cost)
    if (
        v.ndim != 2
        or not v.size
        or v.shape != a.shape
        or a.dtype.kind not in "ui"
        or not 0 < a.min() <= a.max() <= 100000000
        or type(cap) is not int
        or type(m) is not int
        or not 1 <= cap <= 100000
        or not 1 <= m <= v.shape[1]
        or method not in METHODS
    ):
        raise ValueError("Check cost matrix, capacity and query")
    pair, stats = extension("tolerance").run(a, v, cap, m, METHODS.index(method))
    return pair, dict(zip(FIELDS, stats.T, strict=True))


def prices(signal, prior, pair, goal):
    if (
        goal not in ("mass", "complete")
        or prior.ndim != 2
        or not np.isfinite(prior).all()
        or prior.min() <= 0
        or prior.max() >= 1
        or pair.shape != (*signal.null.shape[:2], 2)
        or not np.isfinite(pair).all()
    ):
        raise ValueError("Invalid response inputs")
    p = prior[:, : pair.shape[1]]
    delta = np.maximum(0.0, pair[:, :, 0] - pair[:, :, 1])
    if goal == "mass":
        scale = 1.0
        cutoff = delta
    else:
        u = -np.log1p(-prior)
        r = u.sum(1, keepdims=True) - u[:, : pair.shape[1]] - pair[:, :, 0]
        if np.min(r) < -1.0e-7:
            raise ValueError("Inconsistent terminal values")
        scale = np.exp(-np.maximum(r, 0.0))
        cutoff = -np.expm1(-delta)
    w, after = signal.expected(prior)
    diff = after - cutoff[:, :, None]
    switch = np.where((p > cutoff)[:, :, None], -diff, diff)
    gain = (w * np.maximum(0.0, switch)).sum(2) * scale
    return np.where(pair[:, :, 1] < 0.0, 0.0, gain)

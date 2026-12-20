"""Bayes ceiling with a fixed number of binary observations per position.

Scores use only the shared receiver's probability distribution on the paid prefix.
The source is unavailable. The ceiling presumes perfect separation of leaders.
"""

import numpy as np


def coverage(prob, depth):
    if (
        prob.ndim != 2
        or len(prob) == 0
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or depth not in (1, 2, 3, 4)
        or prob.shape[1] < (1 << depth)
        or np.max(np.abs(prob.sum(1) - 1)) > 1.0e-5
    ):
        raise ValueError("Invalid public mass or maximum depth")
    ix = np.argsort(-prob, axis=1, kind="stable")[:, : (1 << depth)]
    masses = np.take_along_axis(prob, ix, axis=1).astype("f8")
    return ix, masses.cumsum(1)[:, (1 << np.arange(depth + 1)) - 1]


def allocate(values, count):
    """Integer dynamic program. Resolve ties toward fewer observations at the latest site."""
    if (
        values.ndim != 2
        or not len(values)
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or not 0 <= count <= len(values) * (values.shape[1] - 1)
    ):
        raise ValueError("Invalid budget")
    # Score resolution one part in 2^20. The common zero-depth term cancels.
    scale = 1 << 20
    score = np.rint(values * scale).astype("i8")
    if score.min() < 0 or score.max() > scale + 16 or (np.diff(score, axis=1) < 0).any():
        raise ValueError("Expected nested masses")
    n, k = values.shape
    back = np.empty((n, count + 1), "i2")
    old = np.full(count + 1, -(1 << 55), "i8")
    old[0] = 0
    candidate = np.empty((k, count + 1), "i8")
    for j in range(n):
        candidate.fill(-(1 << 56))
        for b in range(min(k, count + 1)):
            candidate[b, b:] = old[: count + 1 - b] + score[j, b]
        back[j] = np.argmax(candidate, axis=0)
        old = candidate.max(0)
    out = np.zeros(n, "i2")
    remain = count
    for j in range(n - 1, -1, -1):
        out[j] = back[j, remain]
        remain -= int(out[j])
    if remain or int(score[np.arange(n), out].sum()) != old[count]:
        raise ArithmeticError("Inconsistent allocation")
    return out


def plan(prob, bits, depth):
    candidate, value = coverage(prob, depth)
    order = allocate(value, bits)
    return candidate, order, value

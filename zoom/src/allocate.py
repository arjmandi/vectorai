"""Allocate a batch's limited number of evidence slots without looking at labels."""

import numpy as np


def assign(gains, lengths, budgets, floor=1, ceiling=32):
    """Nested maximum-gain prefixes for nonincreasing marginal utilities."""
    n, m = gains.shape
    if floor < 0 or floor > ceiling or np.any(lengths < floor) or np.any(lengths > m):
        raise ValueError("incompatible lengths")
    if not np.all(np.isfinite(gains)):
        raise ValueError("Invalid gain")
    limits = np.minimum(lengths, ceiling)
    eligible = (np.arange(m)[None, :] >= floor) & (np.arange(m)[None, :] < limits[:, None])
    if np.any(
        (np.diff(gains, axis=1) > 1e-8) & eligible[:, 1:] & (np.arange(1, m)[None, :] > floor)
    ):
        raise ValueError("marginal gains must decrease")
    rows, cols = np.where(eligible)
    order = np.argsort(-gains[rows, cols], kind="stable")
    result = []
    for budget in budgets:
        target = int(budget)
        if target < n * floor or target > int(limits.sum()):
            raise ValueError("budget outside feasible range")
        v = rows[order[: target - n * floor]]
        size = floor + np.bincount(v, minlength=n)
        assert size.sum() == target and np.all(size <= limits)
        result.append(size)
    return result


def utility(logits, ok, temperature=1.0, normalize=0.0):
    """Blend calibrated marginal inclusion and total probability normalization."""
    p = np.where(ok, 1 / (1 + np.exp(np.clip(-logits / temperature, -70, 70))), 0.0)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-10) ** normalize

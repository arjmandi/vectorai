"""Fixed upgrade controls conditional on the number of proposed title slots."""

import numpy as np


def policy_rows(k, lines, scores):
    """For each predicted count, decide in advance which hash-order slots receive review."""
    if not set(np.unique(k)).issubset({2, 4}) or len(k) != len(lines) or len(k) != len(scores):
        raise ValueError("Check number of possible slots")
    two, four = np.meshgrid(np.arange(4), np.arange(16), indexing="ij")
    code = np.where(k[:, None] == 2, two.ravel(), four.ravel())
    score = np.take_along_axis(scores[:, :, 0], code, axis=1)
    cost = sum(lines[:, i, None] * ((code >> i) & 1) for i in range(lines.shape[1]))
    return cost, score


def frontier(cost, value, target, info=False):
    """Best convex combination of two ordered or unordered fixed options on a boundary."""
    cost = np.asarray(cost, float)
    value = np.asarray(value, float)
    target = np.asarray(target, float)
    if cost.shape != value.shape or target.shape != (len(cost),) or cost.ndim != 2:
        raise ValueError("Check dimensions")
    if len(cost) > 1024:
        raise ValueError("Evaluate in smaller blocks")
    first = cost[:, :, None]
    last = cost[:, None, :]
    limit = target[:, None, None]
    allowed = (first <= limit) & (last >= limit)
    gap = last - first
    weight = np.divide(limit - first, gap, out=np.zeros_like(gap), where=gap > 0)
    # A degenerate tie selects a pure plan. Both orderings occur explicitly.
    expected = (1 - weight) * value[:, :, None] + weight * value[:, None, :]
    expected[~allowed] = -np.inf
    best = expected.max((1, 2))
    if not np.isfinite(best).all():
        raise ValueError("No matching allocation")
    if not info:
        return best
    a, b = np.divmod(expected.reshape(len(cost), -1).argmax(1), cost.shape[1])
    return best, a, b, weight[np.arange(len(cost)), a, b]

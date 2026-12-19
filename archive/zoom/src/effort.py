"""Allocate a batch quota using the discrete concavity of maximum interval capture."""

import numpy as np


def assign(rewards, total, tol=1.0e-10):
    v = np.asarray(rewards, dtype="d")
    if (
        v.ndim != 2
        or not v.size
        or not np.isfinite(v).all()
        or not isinstance(total, (int, np.integer))
        or not len(v) <= total <= v.size
    ):
        raise ValueError("Invalid group rewards or quota")
    gain = np.diff(v, axis=1)
    if (gain < -tol).any() or (np.diff(gain, axis=1) > tol).any():
        raise ValueError("No concavity guarantee")
    # Round-off in equal increments is resolved in favor of earlier increments.
    gain = np.minimum.accumulate(gain, axis=1)
    sequence = np.argsort(-gain.ravel(), kind="stable")[: total - len(v)]
    result = np.ones(len(v), dtype=int)
    if len(sequence):
        result += np.bincount(sequence // gain.shape[1], minlength=len(v))
    assert result.sum() == total
    return result


def distance(locations, k, gap):
    """Select greedily in score order. Count the last-resort fill separately."""
    if k < 1 or gap < 1 or locations.ndim != 2 or k > locations.shape[1]:
        raise ValueError("Invalid suppression radius")
    out = np.zeros((len(locations), k), "i")
    fill = np.zeros(len(locations), int)
    for i, seq in enumerate(locations):
        seen = set()
        mark = []
        for j in seq:
            if j in seen:
                continue
            mark.append(j)
            if len(mark) == k:
                break
            seen.update(range(j - gap + 1, j + gap))
        if len(mark) < k:
            fill[i] = k - len(mark)
            mark.extend(j for j in seq if j not in mark)
        out[i] = mark[:k]
    return out, fill


def allocate(v, total):
    """Solve the separable fractional relaxation and round just the last query.

    Columns are values attainable with at most c units, c an integer starting
    at 0. Costs are upper bounds. The row-wise best value must be monotone.
    """
    rewards = np.asarray(v, dtype="d")
    if (
        rewards.ndim != 2
        or not rewards.size
        or not np.isfinite(rewards).all()
        or (np.diff(rewards, axis=1) < -1.0e-10).any()
    ):
        raise ValueError("Need monotone attainable values")
    n, k = rewards.shape
    if not isinstance(total, (int, np.integer)) or total < 0 or total > n * (k - 1):
        raise ValueError("Check quota")
    edges = []
    for i, y in enumerate(rewards):
        hull = []
        for j, t in enumerate(y):
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (y[b] - y[a]) * (j - b) > (t - y[b]) * (b - a):
                    break
                hull.pop()
            hull.append(j)
        for a, b in zip(hull, hull[1:], strict=False):
            edges.append(((y[b] - y[a]) / (b - a), i, a, b))
    edges.sort(key=lambda t: (-t[0], t[1], t[2]))
    limits = np.zeros(n, int)
    diff = 0.0
    for slope, i, a, b in edges:
        if not total:
            break
        assert limits[i] == a
        if b - a <= total:
            limits[i] = b
            total -= b - a
        else:
            diff = rewards[i, a] + total * slope - rewards[i, a + total]
            limits[i] = a + total
            total = 0
            break
    return limits, max(0.0, float(diff))

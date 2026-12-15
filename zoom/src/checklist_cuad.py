"""Convert external span proposals to word-aligned, question-specific evidence forecasts."""

import numpy as np


def describe(n, spans):
    """Features at each word block, without looking at references or their count."""
    pos = np.arange(n)
    if not spans:
        out = np.zeros((n, 24), "f")
        out[:, [0, 5, 6, 9, 10, 11, 12, 13, 14]] = -50
        out[:, [1, 3, 4]] = n
        return out, np.zeros(n, bool)
    a, b, delta = np.asarray(spans).T
    if np.any((a < 0) | (b <= a) | (b > n)) or not np.isfinite(delta).all():
        raise ValueError("Invalid proposal")
    if np.any(np.diff(delta) > 1e-5):
        raise ValueError("Expected best score first")
    dist = np.maximum(0, np.maximum(a - pos[:, None], pos[:, None] - b + 1))
    includes = dist == 0
    index = dist.argmin(1)
    closest = dist.min(1)
    best = delta[index]
    length = b - a
    weight = np.exp(delta - delta[0])
    count = includes.sum(1)
    lower = min(-50, delta[-1] - 1)
    nearby = np.max(delta - 0.25 * dist, axis=1)
    most = np.where(count > 0, best, lower)
    start = pos - a[index]
    end = b[index] - 1 - pos
    out = [
        most,
        closest,
        index,
        dist[:, 0],
        length[index],
        best,
        delta[0],
        best - delta[0],
        count,
        nearby,
        np.max(delta - dist, axis=1),
        delta[0] - 0.25 * dist[:, 0],
        np.r_[lower, most[:-1]],
        np.r_[most[1:], lower],
        delta[-1],
        (includes * weight).sum(1) / weight.sum(),
        (includes * np.exp(-length / 12)).sum(1),
        start,
        end,
        start / length[index],
        np.maximum(0, np.minimum(start, end)),
        includes[:, 0],
        len(delta),
        length[0],
    ]
    return np.column_stack([np.broadcast_to(z, n) for z in out]).astype("f"), count > 0


def features(req):
    n, d = req.shape
    if len(req.candidates) != d:
        raise ValueError("Missing scored categories")
    out = np.empty((n, d, 31), "f")
    seen = np.zeros((n, d), bool)
    for j, spans in enumerate(req.candidates):
        out[:, j, :24], seen[:, j] = describe(n, spans)
    pos = np.arange(n)[:, None]
    out[:, :, 24] = pos
    out[:, :, 25] = n - pos
    out[:, :, 26] = pos / n
    out[:, :, 27] = np.arange(d)
    out[:, :, 28] = n
    out[:, :, 29] = seen.sum(1, keepdims=True)
    out[:, :, 30] = req.cost[:, None]
    if not np.isfinite(out).all():
        raise ValueError("Check block features")
    return out, seen

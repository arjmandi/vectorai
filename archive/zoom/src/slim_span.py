"""Compact reader statistics. Only visible passage tokens may receive answer credit."""

import numpy as np
from scipy.special import logsumexp

BEGIN, END, PEAK, NULL, GAP, CONF, CORE, RELATIVE, LENGTH, PEAKCONF = range(10)


def pack(qids, docs, width=384):
    """Truncate the passage on the right, retaining the whole question and three specials."""
    if len(qids) != len(docs) or not len(qids) or width < 4:
        raise ValueError("Provide at least one matched pair")
    at = np.fromiter((len(q) + 2 for q in qids), dtype="i")
    n = np.minimum(np.fromiter(map(len, docs), dtype="i"), width - at - 1)
    if np.min(n) < 1:
        raise ValueError("A document needs a visible token")
    w = min(width, (int((at + n).max()) + 8) // 8 * 8)
    ids = np.zeros((len(at), w), dtype="i")
    types = np.zeros_like(ids)
    for i, (q, d) in enumerate(zip(qids, docs, strict=True)):
        start, stop = int(at[i]), int(at[i] + n[i])
        ids[i, 0] = 101
        ids[i, 1 : start - 1] = q
        ids[i, start - 1] = 102
        ids[i, start:stop] = d[: n[i]]
        ids[i, stop] = 102
        types[i, start : stop + 1] = 1
    return ids, types, at, n


def summarize(output, at, n, limit=30):
    """Choose one span per row. The others supply confidence without a second neural read."""
    z = np.asarray(output, dtype=np.float32)
    at, n = np.asarray(at, int), np.asarray(n, int)
    if (
        z.ndim != 3
        or z.shape[2] != 2
        or not len(z)
        or limit < 1
        or at.shape != (len(z),)
        or n.shape != at.shape
        or np.any(at < 1)
        or np.any(n < 1)
        or np.any(at + n > z.shape[1])
    ):
        raise ValueError("Bad reader output or offsets")
    row = np.arange(len(z))
    ix = np.arange(n.max())
    value = z[row[:, None], np.minimum(z.shape[1] - 1, at[:, None] + ix)]
    mask = ix < n[:, None]
    if not np.isfinite(value[mask]).all() or not np.isfinite(z[:, 0]).all():
        raise ValueError("Nonfinite reader score")
    value[~mask] = -np.inf
    s, e = value.transpose(2, 0, 1)
    limit = min(limit, n.max())
    tail = np.lib.stride_tricks.sliding_window_view(
        np.pad(e, ((0, 0), (0, limit - 1)), constant_values=-np.inf), limit, axis=1
    )
    scores = (s[:, :, None] + tail).reshape(len(z), -1)
    best = scores.argmax(1)
    first, delta = np.divmod(best, limit)
    last = first + delta
    peak = scores[row, best]
    scores[row, best] = -np.inf
    gap = peak - np.maximum(-100.0, scores.max(1))
    null = z[:, 0].sum(1)
    mass = logsumexp(value, axis=1)
    confidence = peak - mass.sum(1)
    joint = peak - np.logaddexp(mass, z[:, 0]).sum(1)
    relative = mass.sum(1) - null
    center = (s + e) * 0.5
    core = center[row, (first + last) // 2] - logsumexp(center, axis=1)
    return np.column_stack(
        [first, last + 1, peak, null, gap, confidence, core, relative, n, joint]
    ).astype("f")

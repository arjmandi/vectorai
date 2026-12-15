"""Self-contained decisions from a compact set of question-conditioned document token scores."""

import numpy as np
from scipy.special import logsumexp


def anchors(logit, limit=30):
    """Choose one valid span, marginal confidence and end-point separation per address.

    Values of the optional question-dependent null token are zero.
    """
    s = np.asarray(logit, "f")
    if s.ndim != 3 or s.shape[2] != 3 or limit < 1 or not s.shape[1] or not np.isfinite(s).all():
        raise ValueError("Invalid pointer scores")
    start = s[:, :, 0]
    end = s[:, :, 1]
    n = len(s)
    limit = min(limit, s.shape[1])
    v = np.lib.stride_tricks.sliding_window_view(
        np.pad(end, ((0, 0), (0, limit - 1)), constant_values=-np.inf), limit, axis=1
    )
    pairs = start[:, :, None] + v
    top = pairs.reshape(n, -1)
    index = top.argmax(1)
    a, extra = np.divmod(index, limit)
    b = a + extra
    idx = np.arange(n)
    z = top[idx, index].copy()
    top[idx, index] = -np.inf
    gap = z - np.maximum(top.max(1), -100.0)
    normalizer = logsumexp(s.astype("d"), axis=1)
    score = normalizer.mean(1)
    confidence = z - np.logaddexp(normalizer[:, :2], 0.0).sum(1)
    c = (a + b) // 2
    center = s[idx, c, 2] - np.logaddexp(normalizer[:, 2], 0.0)
    return np.column_stack([a, b + 1, score, confidence, gap, center])


def votes(prior, pointers, weight=0.5, bonus=0.0):
    """Mix the paragraph forecast with the location evidence and its peakiness."""
    if pointers.ndim != 3 or pointers.shape[2] != 6 or prior.shape != pointers.shape[:2]:
        raise ValueError("Expected one pointer per prior")
    if not np.isfinite(pointers).all() or not np.isfinite(prior).all():
        raise ValueError("Nonfinite score")
    x = prior + weight * pointers[:, :, 2] + bonus * pointers[:, :, 3]
    chosen = x.argmax(1)
    p = x - logsumexp(x, axis=1, keepdims=True)
    pos = np.arange(len(x)), chosen
    detail = pointers[pos]
    # The confidence is a ranking statistic. Reliability is measured empirically.
    log_address = p[pos]
    log_pair = detail[:, 3]
    log_core = detail[:, 5]
    stats = np.column_stack(
        [
            log_address + log_pair,
            log_address,
            log_pair,
            detail[:, 4],
            log_address + log_pair + 0.4 * log_core,
            detail[:, 2],
        ]
    )
    return chosen, stats

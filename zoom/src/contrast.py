"""Bound the potential gain over a shared reference rather than the absolute logits."""

import numpy as np

from .bounded_pair import Verdict


def relative(raw, anchor, cap, scale, shape="clip"):
    if not (cap >= 0 and scale >= 0 and np.isfinite(cap + scale)):
        raise ValueError("Invalid cap or scale")
    score = scale * (raw - anchor)
    if shape == "clip":
        return np.minimum(score, cap)
    if shape == "tanh":
        return cap * np.tanh(score / max(cap, 1.0e-10))
    if shape == "soft":
        # Smooth positive ceiling. The correction at zero is exactly zero.
        return (
            cap - cap * np.exp(-np.maximum(score, 0.0) / max(cap, 1.0e-10)) + np.minimum(score, 0.0)
        )
    raise ValueError(shape)


def solve(prior, lengths, observe, cap, scale, shape="clip"):
    """Batched decision. Each callback sees aligned arrays of row and column requests."""
    b = np.asarray(prior, dtype="d")
    n, k = b.shape
    m = np.asarray(lengths, dtype=int)
    if not (
        k >= 1
        and m.shape == (n,)
        and np.all(m >= 1)
        and np.all(m <= k)
        and np.isfinite(b).all()
        and np.all(np.diff(b, axis=1) <= 0)
    ):
        raise ValueError("Invalid priors")
    relative(np.zeros(1), 0.0, cap, scale, shape)
    w = np.zeros(n, int)
    seen = np.zeros(n, int)
    gap = np.full(n, np.inf)
    best = b[:, 0].copy()
    anchor = np.zeros(n)
    if k == 1 or scale == 0:
        return Verdict(w, seen, gap)
    active = np.flatnonzero(m > 1)
    for j in range(1, k):
        gap[active] = best[active] - (b[active, j] + cap)
        active = active[gap[active] < 0]
        if not len(active):
            break
        rows = np.repeat(active, 2) if j == 1 else active
        cols = np.tile([0, 1], len(active)) if j == 1 else np.full(len(active), j)
        score = np.asarray(observe(rows, cols), dtype="d")
        if score.shape != rows.shape or not np.isfinite(score).all():
            raise ValueError("Invalid response")
        if j == 1:
            anchor[active] = score[::2]
            score = score[1::2]
        new = b[active, j] + relative(score, anchor[active], cap, scale, shape)
        change = active[new > best[active]]
        best[active] = np.maximum(best[active], new)
        w[change] = j
        gap[active] = np.inf
        seen[active] = j + 1
        active = active[m[active] > j + 1]
    return Verdict(w, seen, gap)


def complete(b, raw, m, cap, scale, shape="clip"):
    ids = np.arange(b.shape[1])[None, :]
    delta = relative(raw, raw[:, :1], cap, scale, shape)
    return np.where(ids < m[:, None], b + delta, -np.inf).argmax(1)

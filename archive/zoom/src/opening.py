"""Give the largest possible number of readers their first paragraph at each cap."""

import numpy as np

from .allotment import bounds, curve, path


def first(c, v, amount, limit=4096):
    cost, value = curve(c, v)
    caps, _, lo, hi = bounds(cost, amount, limit)
    available = np.flatnonzero(hi > 0)
    order = available[np.argsort(cost[available, 0], kind="stable")]
    lo[order] = 1
    rest, _ = path(cost, value, lo, hi)
    who = np.r_[order, rest[:, 0]]
    site = np.r_[np.zeros(len(order), dtype="i"), rest[:, 1]]
    words = cost[who, site].cumsum()
    k = np.searchsorted(words, caps, side="right")
    return np.stack([np.bincount(who[:i], minlength=len(cost)) for i in k], axis=1)


def integrated(c, utility, gains, anchor, plan, patience):
    """Integral of mean utility over possible stopping budgets after the initial grant."""
    cost, value = curve(c, utility)
    _, _, lo, hi = bounds(cost, [max(1, anchor)], 4096, anchor)
    pairs, chunks = path(cost, value, lo, hi, plan, len(cost) * patience)
    who, col = pairs.T
    end = np.cumsum(cost[who, col])
    total = end[-1] if len(end) else 0
    coeff = 1 - end / max(1, total) if not patience else np.exp(-end / (len(cost) * patience))
    gain = np.diff(gains, axis=1, prepend=0.0)
    paid = (np.arange(c.shape[1])[None, :] < lo[:, None]) * gain
    return (paid.sum() + np.dot(coeff, gain[who, col])) / len(cost), len(end), chunks

"""Whole-book quality references at matched budgets, including exact fixed mixtures."""

import numpy as np

from .cress_grade import OLD, flags
from .guten import check
from .native import extension

CATEGORIES = (
    "fixed",
    "mixture",
    "capped",
    "direct_paid",
    "direct_nested",
    "direct_8",
    "direct",
    "unlimited",
)
MARKETS = ("fixed", "direct", "either")
ENDPOINTS = (
    ("f1", 48),
    ("hit", 48),
    ("f1", 112),
    ("hit", 112),
    ("f1", 224),
    ("hit", 224),
    ("f1", "mean"),
    ("hit", "mean"),
)
EPS = 1.0e-8


def families(g):
    f = flags()
    old = np.ones(OLD, bool)
    return np.column_stack(
        [
            np.r_[f["steady"], old],
            np.r_[f["kind"] == "cap", ~old],
            np.r_[f["direct"], old],
            np.r_[f["nested"], [not k.endswith("__independent") for k in g.old]],
            np.r_[f["kind"] != "shuffle", old],
        ]
    ).astype("i")


def aggregate(weights, counts, values):
    """Eight scores in points for each whole-policy realization, no pooled token counts."""
    n = weights @ counts
    check((n > 0).all() and values.shape[-2:] == (3, 2) and len(weights.shape) == 2)
    s = weights @ values.reshape(len(counts), -1)
    s *= 100.0 / n[:, None]
    y = s.reshape((len(n), *values.shape[1:]))
    return np.concatenate([y, y.mean(-2, keepdims=True)], axis=-2).reshape((*y.shape[:-2], 8))


def frontier(scores, calls, types, landmarks, eight):
    ans = extension("cress_front").frontier(scores, calls, types, landmarks, eight)
    y, ids, right, alpha, cheapest = ans
    check(y.shape == (len(scores), 3, len(CATEGORIES), 8) and ids.shape == y.shape)
    check(cheapest.shape == (len(scores), 4, 2, len(MARKETS)))
    check((np.isnan(y) == (ids < 0)).all() and (alpha >= 0).all() and (alpha <= 1).all())
    check((np.isnan(y[:, :, 0]) == np.isnan(y[:, :, 1])).all())
    check(np.nanmin(y[:, :, 1] - y[:, :, 0], initial=0.0) >= -1.0e-9)
    check(np.nanmin(y[:, :, 2] - y[:, :, 0], initial=0.0) >= -1.0e-9)
    check(np.nanmin(y[:, :, 3] - y[:, :, 4], initial=0.0) >= -1.0e-9)
    check(np.nanmin(y[:, :, 7] - y[:, :, 6], initial=0.0) >= -1.0e-9)
    return y, ids, right, alpha, cheapest


def linear_oracle(x, calls, which, budget):
    """Small-matrix validation by enumerating every two-point mixture."""
    n = np.flatnonzero(which)
    left = n[calls[n] <= budget]
    right = n[calls[n] > budget]
    if not len(left):
        return np.full(x.shape[1], np.nan)
    best = x[left].max(0)
    if len(right):
        for j in left:
            weight = ((budget - calls[j]) / (calls[right] - calls[j]))[:, None]
            best = np.maximum(best, (x[j] + weight * (x[right] - x[j])).max(0))
    return best

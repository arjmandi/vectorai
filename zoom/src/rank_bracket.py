"""Enclose prior-inspection Shapley values by the distribution of a rival threshold."""

from operator import index

import numpy as np

from .discount_curve import discounts
from .native import extension
from .review_gradient import prepare

SPLITS = ("count", "mass", "spread", "impact")


def bracket(full, a, b, bins, method="count", k=10, *, pad=2.0e-12):
    """Zero bins requests the exact sum. Other levels limit the number of cells."""
    p, u, v = prepare(full, a, b)
    if (
        method not in SPLITS
        or type(bins) is bool
        or index(bins) < 0
        or not np.isfinite(pad)
        or pad < 0
    ):
        raise ValueError("Check resolution")
    low, high, groups = extension("rank_bracket").all(
        p, u, v, discounts(k), index(bins), SPLITS.index(method)
    )
    if (
        not (np.isfinite(low) & np.isfinite(high)).all()
        or np.min(low) < -2.0e-10
        or (high + 2.0e-10 < low).any()
        or np.max(high - p) > 2.0e-10
    ):
        raise ArithmeticError("Empty or invalid envelope")
    return np.maximum(low - pad, 0.0), np.minimum(high + pad, p), groups

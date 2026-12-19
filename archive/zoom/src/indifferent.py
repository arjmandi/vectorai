"""Preserve exact address symmetries before computing value-of-information bids."""

import numpy as np


def representatives(words, utility, width):
    """First occurrence of each identical replacement problem, within a query."""
    cost = np.asarray(words)
    values = np.asarray(utility)
    if (
        cost.ndim != 2
        or not cost.size
        or cost.dtype.kind not in "ui"
        or np.any(cost <= 0)
        or cost.shape != values.shape
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or type(width) is not int
        or not 1 <= width <= cost.shape[1]
    ):
        raise ValueError("Check values, integer word costs and number of possible reviews")
    # Sort lexicographically by cost then by the original unrounded utility. Stable
    # sorting keeps the first occurrence as the representative, including +/-0.
    c, v = cost[:, :width], values[:, :width]
    idx = np.lexsort((v, c), axis=1)
    row = np.arange(len(c))[:, None]
    u, r = c[row, idx], v[row, idx]
    start = np.ones(idx.shape, bool)
    start[:, 1:] = (u[:, 1:] != u[:, :-1]) | (r[:, 1:] != r[:, :-1])
    first = np.maximum.accumulate(start * np.arange(width), axis=1)
    out = np.empty_like(idx)
    out[row, idx] = idx[row, first]
    return out


def restore(pair, mapping):
    """Share only the two constrained values. Keep individual channels and fees."""
    a = np.asarray(pair)
    m = np.asarray(mapping)
    if (
        m.ndim != 2
        or not m.size
        or a.shape != (*m.shape, 2)
        or m.dtype.kind not in "ui"
        or m.min() < 0
        or m.max() >= m.shape[1]
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Check constrained pairs and representatives")
    row = np.arange(len(m))[:, None]
    if np.any(m > np.arange(m.shape[1])) or not np.array_equal(m[row, m], m):
        raise ValueError("Expected first representatives")
    return a[row, m]

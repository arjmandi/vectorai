"""Minimum changes to make the first joint screen nonempty for every question."""

import numpy as np

from .allotment import curve, invoice
from .allowance import choose
from .opening import first


def assign(c, cap, limit):
    cost = np.asarray(c)
    if (
        cost.ndim != 2
        or not cost.size
        or cost.dtype.kind not in "ui"
        or not isinstance(cap, (int, np.integer))
        or not isinstance(limit, (int, np.integer))
        or cost.min() <= 0
        or cost.shape[1] > 255
        or len(cost) > 4096
        or not 0 <= cap <= 10**7
        or not 1 <= limit <= 8192
    ):
        raise ValueError("Check opening costs")
    n, k = cost.shape
    minimum = cost.min(1)
    if minimum.max() > limit or minimum.sum() > cap:
        return None
    if cost[:, 0].sum() <= cap and cost[:, 0].max() <= limit:
        return np.zeros(n, "i")
    index = np.where(cost <= limit, np.arange(k)[None, :], cost.argmin(1)[:, None])
    fee = np.take_along_axis(cost, index, 1)
    leap = n * (k - 1) + 1
    priority = leap * (index == 0) + k - index
    pick = choose(priority, fee, cap)
    return index[np.arange(n), pick.actions]


def opening(c, v, stages, limit=4096):
    cost, value = curve(c, v)
    if not len(stages):
        raise ValueError("Need a first screen")
    idx = assign(cost, len(c) * stages[0], limit)
    if idx is None:
        raise ValueError("It is impossible to cover every request")
    order = np.arange(c.shape[1])[None, :]
    perm = np.where(order == 0, idx[:, None], np.where(order <= idx[:, None], order - 1, order))
    w = np.take_along_axis(cost, perm, axis=1)
    gain = np.take_along_axis(np.diff(value, axis=1, prepend=0.0), perm, axis=1)
    depth = first(w, np.minimum(8.0, np.cumsum(gain, axis=1)), stages, limit)
    if depth.min() < 1 or (invoice(depth, w).sum(0) > len(cost) * np.array(stages)).any():
        raise ArithmeticError("Invalid protected opening")
    return perm, depth

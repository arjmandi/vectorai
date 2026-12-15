"""Exact purchase decisions for large token limits using a sparse Pareto curve."""

from dataclasses import dataclass

import numpy as np

from .native import extension

DEPTH = np.array([0, 4, 8, 16, 24, 32, 48, 64, 96], "i")
SCALE = 2**20
BLOCK = 32


@dataclass
class Trade:
    choice: np.ndarray
    cost: np.ndarray
    gain: np.ndarray
    states: int
    examined: int
    peak: int


def allocate(value, fees, cap):
    a, w = np.asarray(value), np.asarray(fees)
    if (
        a.ndim != 2
        or a.shape != w.shape
        or min(a.shape) == 0
        or not np.isfinite(a).all()
        or w.dtype.kind not in "iu"
        or np.any(w < 0)
        or w.max() > 2000001
        or np.max(np.abs(a)) > 1000
        or not isinstance(cap, (np.integer, int))
        or not 0 <= cap <= 2_000_000
    ):
        raise ValueError("Check allocation")
    v = np.rint(a * SCALE).astype("i")
    out = Trade(*extension("review_spend").allocate(v, w.astype("i"), int(cap)))
    i = np.arange(len(a))
    if (
        w[i, out.choice].sum() != out.cost[-1]
        or out.cost[-1] > cap
        or v[i, out.choice].sum() != out.gain[-1]
        or np.any(np.diff(out.gain) <= 0)
        or np.any(np.diff(out.cost) <= 0)
    ):
        raise ArithmeticError("Invalid price curve")
    return out


def prices(tokens):
    t = np.asarray(tokens)
    if (
        t.ndim != 2
        or t.shape[1] != 96
        or t.dtype.kind not in "iu"
        or not len(t)
        or t.min() < 1
        or t.max() > 384
    ):
        raise ValueError("Check actual fees")
    return np.column_stack((np.zeros(len(t), "i"), t.cumsum(1, dtype="i")[:, DEPTH[1:] - 1]))


def order(value, cost, cap, first=None):
    """For the second wave, fix narrower starts and allow EIGHT to grow."""
    a = np.asarray(value, "d")
    c = np.asarray(cost)
    if (
        a.ndim != 2
        or a.shape != c.shape
        or a.shape[1] != len(DEPTH)
        or np.any(c[:, 0] != 0)
        or np.any(np.diff(c, axis=1) <= 0)
    ):
        raise ValueError("Check menu")
    if first is not None:
        p = np.asarray(first)
        if p.shape != (len(a),) or p.dtype.kind not in "iu" or np.any((p < 0) | (p > 2)):
            raise ValueError("The first wave is 0, 4 or 8")
        j = np.arange(len(DEPTH))[None, :]
        allowed = np.where(p[:, None] == 2, j >= 2, j == p[:, None])
        c = np.where(allowed, c, int(cap) + 1)
    return allocate(a, c, cap)

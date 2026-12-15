"""Opportunity cost of a schedule against mixtures of static competitors."""

from typing import NamedTuple

import numpy as np

from .native import extension


class Mix(NamedTuple):
    value: np.ndarray
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray


def upper(cost, score, quota):
    """For each row, maximize empirical score subject to a mean cost cap.

    A single lottery across every request represented by that row. The same
    pair of policies need not win for two different caps, metrics or rows.
    """
    return Mix(*extension("frontier").frontier(cost, score, quota))


def fixed(priority, cost, bits, stages, depth=64):
    x = np.asarray(priority, "d")
    w = np.asarray(cost)
    h = np.asarray(bits)
    caps = np.asarray(stages)
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or w.shape != x.shape
        or w.dtype.kind not in "ui"
        or w.min() < 1
        or w.max() > 10**8
        or h.shape != x.shape
        or h.dtype.kind not in "ui"
        or h.min() < 0
        or h.max() > 2**31 - 1
        or caps.ndim != 1
        or caps.size == 0
        or caps.dtype.kind not in "ui"
        or caps.min() < 1
        or caps.max() > 10**8
        or not isinstance(depth, int)
        or not 1 <= depth <= x.shape[1]
    ):
        raise ValueError("Check fixed comparison")
    order = np.argsort(-x, axis=1, kind="stable").astype("i")
    return extension("frontier").schedules(order, w, h, caps, depth)

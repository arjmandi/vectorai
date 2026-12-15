"""Knapsack and budget-aware reading controls."""

import numpy as np

from .native import extension


def _cost(cost, cap):
    a = np.asarray(cost)
    if (
        a.ndim != 2
        or not a.size
        or a.dtype.kind not in "iu"
        or a.min() < 1
        or a.max() > 10**8
        or not isinstance(cap, (np.integer, int))
    ):
        raise ValueError("Check integral paragraph lengths")
    return a.astype("i", copy=False)


def fill(order, cost, cap, skip=True):
    seq = np.asarray(order)
    c = _cost(cost, cap)
    if (
        seq.dtype.kind not in "iu"
        or seq.shape != c.shape
        or seq.min() < 0
        or seq.max() >= c.shape[1]
    ):
        raise ValueError("Check order")
    return extension("reading_pack").take(c, seq, int(cap), skip)


def best(value, cost, cap, prune=True):
    a, report = extension("reading_pack").optimize(
        _cost(cost, cap), np.asarray(value, dtype="d"), int(cap), prune
    )
    info = dict(
        zip(
            ("value", "upper", "lower", "words", "forced", "active", "transitions"),
            report.T,
            strict=True,
        )
    )
    if (
        not np.isfinite(report).all()
        or np.any(info["words"] > cap)
        or np.any((info["upper"] - info["value"]) < -1e-8 * np.maximum(1.0, info["value"]))
        or np.any((info["value"] - info["lower"]) < -1e-8 * np.maximum(1.0, info["value"]))
    ):
        raise ArithmeticError("Invalid solution")
    return a, info

"""Exact lower envelope of additive cost when up to k answers may change."""

import numpy as np


def lower(exact, free):
    """Integer additive costs. 'free' may include any mandatory vote cost."""
    x, y = np.asarray(exact), np.asarray(free)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.dtype.kind not in "iu"
        or y.dtype.kind not in "iu"
        or not x.size
        or (y < 0).any()
        or (x < y).any()
        or x.max() > np.iinfo("i8").max // len(x)
    ):
        raise ValueError("Check feasible nonnegative integer costs")
    x, y = x.astype("i8"), y.astype("i8")
    difference = x - y
    order = np.argsort(-difference, kind="stable")
    cost = x.sum() - np.r_[0, np.cumsum(difference[order])]
    return cost, order


def approval(scores, valid, costs, ties, allowed):
    """Find both minimum prices and witnesses, requiring at least one effective vote."""
    from .repair_cost import minimum

    if np.any(valid & ~allowed):
        raise ValueError("A withdrawal cannot itself be an answer")
    if allowed.shape != scores.shape or allowed.dtype != bool or not np.any(allowed):
        raise ValueError("Missing feasible vote")
    both = minimum(scores, valid, costs, ties)
    either = minimum(scores, allowed, costs, ties)
    if both is None or either is None:
        raise ValueError("Unreachable target or invalid ranking")
    return both, either

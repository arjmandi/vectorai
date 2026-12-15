"""A decision procedure for nested top lists with unequal, partially revealed bounds.

The solver uses a state limit. Status -1 means no decision and never certifies a list.
Use the dyadic helper to keep all certificate arithmetic exact in these experiments.
"""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.special import expit

from .native import extension

SCALE = 1 << 24
DENOMINATOR = 1 << 18


def mass(score):
    """Integer mass of a logit, a strictly positive quantized sigmoid."""
    x = np.asarray(score, "d")
    if not np.isfinite(x).all():
        raise ValueError("Check logit array")
    return np.maximum(1, np.rint(expit(x) * SCALE)).astype(np.int64)


def tolerance(r):
    """Round down to the dyadic lattice, so a rounded guarantee implies the nominal one."""
    if not 0 <= r <= 1:
        raise ValueError("Use a regret between zero and one")
    return np.floor(r * DENOMINATOR) / DENOMINATOR


@dataclass(frozen=True)
class Decision:
    order: np.ndarray
    status: np.ndarray
    visited: np.ndarray
    pruned: np.ndarray


def decide(lo, hi, priority, cuts, r, states=10000, direct=False):
    """Input shape (requests, candidates), one preference per address. Higher is better."""
    levels = [index(k) for k in cuts]
    if any(not 1 <= k <= 63 for k in levels):
        raise ValueError("Bad view size")
    order, stats = extension("viewplan").decide(
        lo, hi, priority, np.asarray(levels, "i"), r, index(states), direct
    )
    return Decision(order, *stats.T)


def certificate(lo, hi, order, cuts, r):
    """Check all submitted prefixes again with independent, integer top-sum arithmetic.

    Headroom permits exact signed 64-bit arithmetic for up to 63 positive 24-bit weights.
    Returns one signed slack for each question and each cut. Zero passes.
    """
    left, right, order = (np.asarray(v) for v in (lo, hi, order))
    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.shape != order.shape
        or not 1 <= left.shape[1] <= 63
        or not np.issubdtype(order.dtype, np.integer)
        or not np.all(np.sort(order, axis=1) == np.arange(left.shape[1]))
        or not (np.isfinite(left).all() and np.isfinite(right).all())
        or not np.all((left >= 0) & (left <= right) & (right <= SCALE))
        or not np.all(left.sum(1, dtype="d") > 0)
        or not np.array_equal(left, np.rint(left))
        or not np.array_equal(right, np.rint(right))
        or tolerance(r) != r
    ):
        raise ValueError("Expected dyadic tolerance, complete order and integer mass intervals")
    den = DENOMINATOR
    num = int(den * r)
    lower, u = (np.take_along_axis(a.astype("i8"), order, axis=1) for a in (left, right))
    total = num * lower.sum(1)
    slacks = []
    for k in cuts:
        k = index(k)
        if not 1 <= k <= left.shape[1]:
            raise ValueError("Bad cut")
        x = lower * den
        x[:, k:] += (u[:, k:] - lower[:, k:]) * (den - num)
        best = np.sort(x, axis=1)[:, -k:].sum(1)
        slacks.append(total + den * lower[:, :k].sum(1) - best)
    return np.column_stack(slacks)


def regret(weights, order, cuts):
    """Realized mass loss for the one completed vector. Independent of adversarial check."""
    w, order = np.asarray(weights, "d"), np.asarray(order)
    if w.ndim != 2 or order.shape != w.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Expect finite masses and orders of identical shape")
    if not np.all(np.sort(order, axis=1) == np.arange(w.shape[1])) or np.any(w.sum(1) <= 0):
        raise ValueError("Check permutations and total mass")
    best = np.sort(w, axis=1)[:, ::-1].cumsum(1)
    got = np.take_along_axis(w, order, axis=1).cumsum(1)
    k = np.array([index(i) for i in cuts])
    if not len(k) or k.min() < 1 or k.max() > w.shape[1]:
        raise ValueError("Bad views")
    return (best - got)[:, k - 1] / w.sum(1, keepdims=True)

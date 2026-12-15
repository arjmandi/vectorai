"""Worst-case regret of a funded group of finite observations."""

from dataclasses import dataclass

import numpy as np

from .allowance import choose
from .native import extension

UNITS = 2**24
GUARD = 2.0e-11
LEVELS = (1, 4, 16, 64, 256, 1024)


def study(law, m, bonus, steps=LEVELS):
    b, y = law.prices(bonus)
    return extension("offer_grid").study(b, y, law.null, m.plan, np.asarray(steps, "i"))


def intersect(a, maximum):
    # Direct and affine endpoint evaluations are double precision.
    z = np.asarray(a, "d")
    if (
        z.ndim != 4
        or z.shape[-1] != 2
        or not np.isfinite(z).all()
        or not np.isfinite(maximum)
        or maximum <= 0
    ):
        raise ValueError("Check bounds")
    low = np.maximum.accumulate(np.maximum(0.0, z[..., 0] - GUARD), axis=-1)
    high = np.minimum.accumulate(np.minimum(maximum, z[..., 1] + GUARD), axis=-1)
    if np.any(low > high):
        raise ValueError("Empty intersection")
    return np.stack((low, high), -1)


def candidate(cost, quota, lo, hi):
    return choose(np.rint(((lo + hi) * 0.5) * UNITS).astype(int), cost, quota).actions


def upper(cost, quota, lo, hi, proposed, cancel=True):
    """Given simultaneous boxes, bound the best feasible alternative's advantage."""
    take = np.asarray(proposed)
    if (
        lo.shape != cost.shape
        or hi.shape != cost.shape
        or take.shape != (len(cost),)
        or take.dtype.kind not in "ui"
        or np.any(lo > hi)
        or take.min() < 0
        or take.max() >= cost.shape[1]
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
    ):
        raise ValueError("Check incumbent and boxes")
    ix = (np.arange(len(cost)), take)
    if cost[ix].sum() > quota:
        raise ValueError("Incumbent exceeds budget")
    gaps = hi - lo[ix][:, None]
    if cancel:
        gaps[ix] = 0.0
    rounded = np.ceil(gaps * UNITS)
    if np.max(abs(rounded)) > 2**25:
        raise ValueError("Width out of domain")
    x = choose(rounded.astype("i"), cost, quota)
    return x.gain / UNITS, x.actions


@dataclass
class Refined:
    plan: np.ndarray
    indices: np.ndarray
    upper: float
    rounds: int
    updates: int


def refine(cost, quota, levels, tolerance):
    if (
        levels.ndim != 4
        or levels.shape[:2] != cost.shape
        or levels.shape[-1] != 2
        or levels.shape[2] < 1
        or not np.isfinite(levels).all()
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Incompatible resolution schedule")
    n, k = cost.shape
    last = levels.shape[2] - 1
    depths = np.zeros((n, k), "i")
    cells = levels[:, :, 0].copy()
    unspent = 0
    while True:
        lo, hi = cells[:, :, 0], cells[:, :, 1]
        plan = candidate(cost, quota, lo, hi)
        gap, rival = upper(cost, quota, lo, hi, plan)
        if gap <= tolerance * n:
            return Refined(plan, depths, gap, unspent + 1, int(depths.sum()))
        r = np.flatnonzero(plan != rival)
        rows = np.repeat(r, 2)
        cols = np.column_stack([plan[r], rival[r]]).ravel()
        eligible = (depths[rows, cols] < last) & (hi[rows, cols] > lo[rows, cols])
        if not eligible.any():
            raise ArithmeticError("Requested resolution below working precision")
        i, j = rows[eligible], cols[eligible]
        depths[i, j] += 1
        cells[i, j] = levels[i, j, depths[i, j]]
        unspent += 1

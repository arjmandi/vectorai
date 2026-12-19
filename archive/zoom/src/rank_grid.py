"""Midpoint integration as a control, with an error bound derived from pairwise crossings."""

import numpy as np

from .rank_motion import crossings, mask_for


def batch(y, p, u, n):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Check grid size")
    accum = np.zeros((*u.shape, u.shape[1]), "d")
    for a in range(n):
        t = (a + 0.5) / n
        center = y + t * u[:, :, None]
        v, _ = crossings(center, p, u, False)
        accum += v[:, :, 0]
    return accum / n


def crossing_mass(y, p, u):
    """For each candidate, expected number of pair comparisons that change in the open interval."""
    score = np.asarray(y, dtype="d")
    weight = np.asarray(p, dtype="d")
    rate = np.asarray(u, dtype="d")
    if (
        score.ndim != 3
        or weight.shape != score.shape
        or rate.shape != score.shape[:2]
        or min(score.shape) < 1
        or not all(np.isfinite(a).all() for a in (score, weight, rate))
        or (weight < 0).any()
        or abs(weight.sum(2) - 1).max() > 1e-10
    ):
        raise ValueError("Check finite score process")
    out = np.zeros_like(rate)
    for i in range(rate.shape[1]):
        for j in range(i):
            a = score[:, i, :, None] - score[:, j, None, :]
            b = a + (rate[:, i] - rate[:, j])[:, None, None]
            cross = ((a < 0) & (b > 0)) | ((a > 0) & (b < 0))
            mass = np.einsum("ni,nij,nj->n", weight[:, i], cross, weight[:, j])
            out[:, i] += mass
            out[:, j] += mass
    return out


def loss_bound(q, radius, chosen, first, cap, groups, minimum=1):
    """Tight worst-case additive loss over the independent intervals about the midpoint estimates."""
    if (
        q.ndim != 2
        or radius.shape != q.shape
        or chosen.shape != q.shape
        or chosen.dtype != bool
        or not np.isfinite(radius).all()
        or (radius < 0).any()
        or not np.isfinite(q).all()
        or (q < -1e-10).any()
        or (q > 1 + 1e-10).any()
        or (chosen.sum(1) < minimum).any()
        or not chosen[np.arange(len(chosen)), first].all()
    ):
        raise ValueError("Invalid choice or radius")
    adv = np.clip(np.where(chosen, q - radius, q + radius), 0, 1)
    best = mask_for(adv, first, cap, groups, minimum)
    diff = adv * (best.astype(int) - chosen.astype(int))
    if any((chosen[block].sum() != best[block].sum()) for block in groups):
        raise ValueError("Choices must fill all groups")
    out = np.array([diff[block].sum() / len(block) for block in groups])
    if (out < -1e-10).any():
        raise ArithmeticError("Invalid worst-case loss")
    return np.maximum(0, out)


def compressed(y, p, u, n):
    """Fast expectation on a finite grid. No rounding of midpoint order comparisons."""
    from .native import extension

    v, stats = extension("rank_cells").calculate(y, p, u, n)
    if np.min(v) < -1e-10 or np.max(v) > 1.0000000001 or np.any(np.diff(v, axis=-1) < -1e-10):
        raise ArithmeticError("Invalid sampled rank probabilities")
    if np.max(abs(v.sum(1) - np.arange(1, v.shape[1] + 1))) > 1e-8:
        raise ArithmeticError("Top-k sets must have k members")
    return v, stats

"""Optimistic batch selection for an arbitrary fixed family of feasible evidence sets."""

from dataclasses import dataclass

import numpy as np

from .allocate import assign


def ordered(weights, lengths):
    ok = np.arange(weights.shape[1])[None, :] < lengths[:, None]
    return np.argsort(-np.where(ok, weights, -np.inf), axis=1, kind="stable")


def choose(weights, lengths, total=None, depth=None, floor=1, ceiling=32):
    """Return membership, order and number selected. Ties use lower row then lower address."""
    if (total is None) == (depth is None):
        raise ValueError("Specify either total or fixed depth")
    n, m = weights.shape
    if np.any(lengths < 1) or np.any(lengths > m) or not np.isfinite(weights).all():
        raise ValueError("Invalid score table")
    ix = ordered(weights, lengths)
    if depth is not None:
        if depth < 1:
            raise ValueError("Positive depth required")
        size = np.minimum(depth, lengths)
    else:
        z = np.take_along_axis(weights, ix, axis=1)
        size = assign(z, lengths, [total], floor=floor, ceiling=ceiling)[0]
    selected = np.zeros_like(weights, bool)
    np.put_along_axis(selected, ix, np.arange(m)[None, :] < size[:, None], axis=1)
    return selected, ix, size


@dataclass
class Selection:
    selected: np.ndarray
    order: np.ndarray
    size: np.ndarray
    observed: np.ndarray
    rounds: list[int]


def verify(upper, lengths, observe, **budget):
    """Only score unobserved members of the best feasible optimistic set."""
    bounds = np.asarray(upper, dtype="d").copy()
    observed = np.zeros_like(bounds, bool)
    counts = []
    while True:
        selected, ix, size = choose(bounds, lengths, **budget)
        new = selected & ~observed
        rows, cols = np.where(new)
        if not len(rows):
            return Selection(selected, ix, size, observed, counts)
        scores = np.asarray(observe(rows, cols))
        if (
            scores.shape != rows.shape
            or not np.all(np.isfinite(scores))
            or np.any(scores > bounds[new])
        ):
            raise ValueError("Observation outside promised envelope")
        bounds[new] = scores
        observed[new] = True
        counts.append(len(rows))


def raw(model, x):
    return model.predict(x, prediction_type="RawFormulaVal", thread_count=1)


def extrema(model, x):
    """Exact finite-cell sweep for the last, unavailable, numerical feature of a tree ensemble."""
    cuts = np.array(model.get_borders()[x.shape[1]], dtype="f")
    levels = np.r_[np.float32(-1e30), np.nextafter(cuts, np.float32(np.inf))]
    lo = []
    hi = []
    for base in range(0, len(x), 1024):
        rows = x[base : base + 1024]
        grid = np.empty((len(rows), len(levels), rows.shape[1] + 1), "f")
        grid[:, :, :-1] = rows[:, None]
        grid[:, :, -1] = levels
        v = raw(model, grid.reshape(-1, grid.shape[-1])).reshape(len(rows), -1)
        hi.extend(v.max(1))
        lo.extend(v.min(1))
    return np.array(lo), np.array(hi), len(levels)

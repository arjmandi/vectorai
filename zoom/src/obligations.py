"""Protect low-ranked possibilities by imposing deadlines on a nested reading list."""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class Bounds:
    best: np.ndarray
    worst: np.ndarray
    ceiling: np.ndarray


def ranks(low, high):
    """Tight individual attainable ranks under independent closed intervals. Smaller index wins ties."""
    a, b = np.asarray(low, "d"), np.asarray(high, "d")
    if (
        a.ndim != 2
        or b.shape != a.shape
        or not a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or (a > b).any()
    ):
        raise ValueError("Invalid closed intervals")
    n = a.shape[1]
    addr = np.arange(n)
    before = addr[None, :] < addr[:, None]

    def beats(x, y):
        return (x[:, None, :] > y[:, :, None]) | ((x[:, None, :] == y[:, :, None]) & before)

    best = 1 + beats(a, b).sum(2)
    worst = 1 + (beats(b, a) & ~np.eye(n, dtype=bool)).sum(2)
    # Summing the others separately avoids loss of tiny competing masses by cancellation.
    rest = np.logaddexp.reduce(
        np.where(np.eye(n, dtype=bool)[None], -np.inf, a[:, None, :]), axis=2
    )
    ceiling = np.exp(-np.logaddexp(0.0, rest - b))
    # Keep a strictly positive upper bound for remote finite scores and threshold zero.
    return Bounds(best, worst, np.maximum(ceiling, np.nextafter(0.0, 1.0)))


def deadlines(bounds, protected, targets, threshold):
    b, w, p = bounds.best, bounds.worst, bounds.ceiling
    n = b.shape[1]
    depths = tuple(sorted({index(k) for k in targets}))
    if not depths or min(depths) < 1 or max(depths) > n or not 0 <= threshold <= 1:
        raise ValueError("Invalid protection request")
    flags = np.asarray(protected)
    if flags.dtype != bool or flags.shape not in ((n,), b.shape):
        raise ValueError("Need one protection flag per address")
    due = np.full(b.shape, n, int)
    important = flags | (p > threshold)
    for k in depths[::-1]:
        due[(w <= k) | (important & (b <= k))] = k
    return due


def feasible(due):
    x = np.asarray(due)
    if (
        x.ndim != 2
        or x.shape[1] < 1
        or not np.issubdtype(x.dtype, np.integer)
        or (x < 1).any()
        or (x > x.shape[1]).any()
    ):
        raise ValueError("Bad deadlines")
    return (np.sort(x, axis=1) >= np.arange(1, x.shape[1] + 1)).all(1)


def schedule(due, priority):
    """Put the weakest eligible item last. Earlier slots keep the most preferred feasible prefix."""
    x = np.asarray(priority, "d")
    if due.shape != x.shape or not feasible(due).all() or not np.isfinite(x).all():
        raise ValueError("No feasible reading order or invalid forecast")
    n, m = due.shape
    rows = np.arange(n)
    order = np.empty((n, m), int)
    used = np.zeros((n, m), bool)
    for k in range(m, 0, -1):
        chosen = np.where((due >= k) & ~used, x, np.inf)
        idx = m - 1 - np.argmin(chosen[:, ::-1], axis=1)
        assert np.isfinite(chosen[rows, idx]).all()
        order[:, k - 1] = idx
        used[rows, idx] = True
    assert (np.take_along_axis(due, order, axis=1) >= np.arange(1, m + 1)).all()
    return order


def guard(low, high, priority, protected, targets, threshold):
    answers = deadlines(ranks(low, high), protected, targets, threshold)
    ok = feasible(answers)
    out = np.full(answers.shape, -1, int)
    if ok.any():
        out[ok] = schedule(answers[ok], np.asarray(priority)[ok])
    return ok, out

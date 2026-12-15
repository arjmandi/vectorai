"""Finite top-list reductions for disjoint equal-length passages."""

from dataclasses import dataclass

import numpy as np


def sufficient(k, width):
    if k < 1 or width < 1:
        raise ValueError("Invalid budget")
    return (2 * width - 1) * (k - 1) + 1


@dataclass(frozen=True)
class Plan:
    locations: tuple[int, ...]
    value: float
    missing_bound: float
    exposed: int


def select(pos, strength, k, width, method="adaptive"):
    """Reference algorithm in Python. Scores can come from any finite nonnegative function."""
    m = sufficient(k, width)
    x = np.asarray(pos)
    y = np.asarray(strength, dtype=np.float64)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or len(set(x)) != len(x)
        or not np.isfinite(y).all()
        or (y < 0).any()
        or method not in ("all", "adaptive", "fixed")
    ):
        raise ValueError("Invalid evidence")
    order = np.lexsort((x, -y))
    limit = min(len(x), m)
    if method == "all":
        limit = len(x)
    n = min(k, limit) if method == "adaptive" else limit
    while True:
        keep = order[:n]
        idx = keep[np.argsort(x[keep])]
        addresses = x[idx].astype(np.int64)
        prev = np.searchsorted(addresses, addresses - width, side="right")
        best = [[(0.0, ())] + [(-np.inf, ())] * k]
        for j, i in enumerate(idx):
            row = [(0.0, ())]
            for t in range(1, k + 1):
                old = best[prev[j]][t - 1]
                extra = (old[0] + y[i], old[1] + (int(x[i]),))
                row.append(min(best[-1][t], extra, key=lambda a: (-a[0], a[1])))
            best.append(row)
        values = best[-1]
        cut = y[order[n]] if n < len(x) else -np.inf
        missing = max(v[0] + (k - j) * cut for j, v in enumerate(values[:-1]))
        score, answer = values[k]
        if n == limit or score > missing:
            if not np.isfinite(score):
                raise ValueError("Insufficient independent sites")
            return Plan(answer, float(score), float(missing), n)
        n = min(limit, n * 2)

"""Threshold algorithms for the scalar competitor, including exact global tree bounds."""

from dataclasses import dataclass

import numpy as np

from .library_dp import check
from .library_search import order, take


def leaf_bound(model):
    scale, bias = model.get_scale_and_bias()
    m = np.asarray(model.get_tree_leaf_counts(), "i")
    y = np.asarray(model.get_leaf_values(), "d")
    a = np.asarray(bias, "d").reshape(-1)
    if (
        a.size != 1
        or m.ndim != 1
        or m.size == 0
        or m.min() < 1
        or m.sum() != len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(scale)
        or not np.isfinite(a[0])
    ):
        raise ValueError("Check scalar tree structure")
    # CatBoost uses double leaf values. The last term cushions summation and affine-scale errors.
    ptr = np.r_[0, m.cumsum()[:-1]]
    largest = np.maximum.reduceat(scale * y, ptr)
    total = np.maximum.reduceat(np.abs(scale * y), ptr).sum() + abs(a[0])
    return float(a[0] + largest.sum() + 1.0e-11 * (1 + total))


@dataclass(frozen=True)
class Scalar:
    power: float = 1.0
    limit: float | None = None

    def __post_init__(self):
        if not (
            np.isfinite(self.power)
            and self.power > 0
            and (self.limit is None or np.isfinite(self.limit))
        ):
            raise ValueError("Invalid transformation")

    def mapping(self, x):
        return x if self.limit is None else -np.logaddexp(-x, -self.limit)

    def prior(self, p):
        return self.power * np.log(np.maximum(1.0e-70, p))

    def ceiling(self, maximum):
        return float(self.mapping(maximum)) if self.limit is None else min(maximum, self.limit)


def mass_prefix(p, amount):
    if not 0 < amount <= 1:
        raise ValueError("Check title reliability")
    return np.minimum(p.shape[1], 1 + (p.cumsum(1) < amount).sum(1))


def top(score, key, ids, k):
    select = np.lexsort((key, -score), axis=1)[:, :k]
    return tuple(take(a, select) for a in (score, key, ids))


@dataclass
class Listing:
    ids: np.ndarray
    opened: np.ndarray
    touched: np.ndarray
    score: np.ndarray


def retrieve(prob, lookup, spec, maximum, k=32, mass=None):
    """For exact thresholding, no information about unopened address scores is required."""
    p = check(prob)
    n, b = p.shape
    if type(k) is not int or k < 1 or not np.isfinite(maximum):
        raise ValueError("Check requested level or bound")
    sequence = order(p)
    law = take(p, sequence)
    adjust = spec.prior(law)
    upper = spec.ceiling(maximum)
    target = mass_prefix(law, mass) if mass is not None else None
    opened = np.zeros(n, "i")
    touched = np.zeros((n, b), bool)
    ids = np.zeros((n, k), "i")
    score = np.full((n, k), -np.inf)
    tie = np.full((n, k), b * k, dtype="i")
    todo = np.arange(n)

    def read(title, r):
        if touched[r, title].any():
            raise ArithmeticError("Duplicate opening")
        touched[r, title] = True
        iv, v = lookup(int(title), r)
        if (
            v.ndim != 2
            or len(v) != len(r)
            or v.shape != iv.shape
            or iv.dtype.kind not in "iu"
            or v.shape[1] < k
            or not np.isfinite(v).all()
            or np.any(v[:, 1:] > v[:, :-1])
            or np.max(v) > maximum
        ):
            raise ValueError("Invalid listing or score exceeds analytical bound")
        return iv[:, :k], spec.mapping(v[:, :k])

    if target is not None:
        # By-book batching, without awaiting any observations.
        allowed = np.arange(b) < target[:, None]
        permitted = np.zeros_like(allowed)
        np.put_along_axis(permitted, sequence, allowed, axis=1)
        shift = spec.prior(p)
        for t in range(b):
            rows = np.nonzero(permitted[:, t])[0]
            if not len(rows):
                continue
            idx, x = read(t, rows)
            keys = np.broadcast_to(t * k + np.arange(k, dtype="i"), x.shape)
            score[rows], tie[rows], ids[rows] = top(
                np.column_stack([score[rows], x + shift[rows, t, None]]),
                np.column_stack([tie[rows], keys]),
                np.column_stack([ids[rows], idx]),
                k,
            )
        opened = target
    else:
        for j in range(b):
            owner = sequence[todo, j]
            idx = np.empty((len(todo), k), "i")
            x = np.empty((len(todo), k))
            for t in np.unique(owner):
                mask = owner == t
                idx[mask], x[mask] = read(t, todo[mask])
            keys = owner[:, None] * k + np.arange(k, dtype="i")
            x += adjust[todo, j, None]
            if j == 0:
                score[todo], tie[todo], ids[todo] = x, keys, idx
            else:
                score[todo], tie[todo], ids[todo] = top(
                    np.column_stack([score[todo], x]),
                    np.column_stack([tie[todo], keys]),
                    np.column_stack([ids[todo], idx]),
                    k,
                )
            opened[todo] += 1
            if j + 1 == b:
                break
            todo = todo[score[todo, -1] <= upper + adjust[todo, j + 1]]
            if len(todo) == 0:
                break
    if np.any(opened != touched.sum(1)) or not np.isfinite(score).all():
        raise ArithmeticError("Uncharged visit or missing selection")
    return Listing(ids, opened, touched, score)

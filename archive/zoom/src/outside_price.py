"""Calibrated passage scoring with only purchased answer logits."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Price:
    reader: float = 1.5
    null: float = 0.5
    locator: float = 0.0


BASE = Price()
GRID = tuple(
    Price(*x)
    for x in product(
        (1.5, 1.0, 2.0, 0.5, 3.0, 5.0, 0.0), (0.5, 0.0, 1.0), (0.0, 0.5, 1.0, 2.0, 4.0)
    )
)
COUNTS = (1, 2, 4, 8)


def opening(prior, head):
    p = np.asarray(prior)
    if p.ndim != 2 or p.shape != head.shape or p.shape[1] != 8 or not np.isfinite(p + head).all():
        raise ValueError("Check prior and pointer")
    return np.argsort(-(p + 2 * head), axis=1, kind="stable")


def payment(order, count):
    if (
        count not in COUNTS
        or order.ndim != 2
        or order.shape[1] != 8
        or not np.all(np.sort(order, axis=1) == np.arange(8))
    ):
        raise ValueError("Expected complete purchase order")
    return np.sort(order[:, :count], axis=1)


def purchased(order, count, prior, head, answer):
    """Select the bought columns before applying the comparison. Unseen values may be NaN."""
    cols = payment(order, count)
    r = np.arange(len(cols))[:, None]
    x = np.stack(
        [prior[r, cols], head[r, cols], answer[r, cols, 2], answer[r, cols, 3]], axis=2
    ).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Missing replies")
    return cols, x


def select(cols, x, price):
    if (
        x.shape != (*cols.shape, 4)
        or not np.isfinite(x).all()
        or np.any(np.diff(cols, axis=1) <= 0)
    ):
        raise ValueError("Pass replies in original rank order")
    p, h, z, w = np.moveaxis(x, -1, 0)
    rank = p + price.reader * (z - price.null * w) + price.locator * h
    return cols[np.arange(len(x)), rank.argmax(axis=1)]


def tune(cols, x, f1, hit):
    """Ties stay with the earliest grid point, which is the original reader's rule."""
    if not len(cols) or f1.shape != hit.shape or f1.shape != (len(cols), 8):
        raise ValueError("Check tune labels")
    r = np.arange(len(cols))
    objective = f1 + hit * 0.25

    def value(price):
        return objective[r, select(cols, x, price)].mean()

    return max(GRID if cols.shape[1] > 1 else [BASE], key=value)


def contrasts(x, clusters, draws=20000):
    """Paired source resampling. The family has exactly ten fixed comparisons."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape != (len(clusters), 10) or not np.isfinite(x).all():
        raise ValueError("Expected ten predeclared effects")
    _, codes = np.unique(clusters, return_inverse=True)
    total = np.bincount(codes)
    value = np.stack([np.bincount(codes, weights=z) for z in x.T], axis=1)
    rng = np.random.default_rng(794014)
    boots = []
    for start in range(0, draws, 128):
        idx = rng.integers(len(total), size=(min(128, draws - start), len(total)))
        boots.append(value[idx].sum(1) / total[idx].sum(1, keepdims=True))
    a = np.concatenate(boots)
    return np.column_stack(
        [x.mean(axis=0), np.quantile(a, [0.025, 0.975, 0.0025, 0.9975], axis=0).T]
    )

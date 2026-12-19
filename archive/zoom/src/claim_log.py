"""Log prefix increments and a sufficient test for the absence of an interior optimum."""

from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass
class Collapse:
    proved: bool
    mass: float
    small: int
    worst: float
    high_bound: float
    threshold: float


def costs(c):
    y = np.asarray(c)
    if (
        y.ndim != 1
        or not len(y)
        or y.dtype.kind not in "iu"
        or np.any(y > 2147483647)
        or np.any(y <= 0)
    ):
        raise ValueError("Check positive word costs")
    return y.astype(np.int64)


def log_increments(p, q, w, order):
    z = np.asarray(order)
    if z.ndim != 1 or z.dtype.kind not in "iu" or np.any(z < 0) or np.any(z >= len(z)):
        raise ValueError("Need a permutation")
    return extension("claim_log").all(p, q, w, z)


def price_knots(steps, fees):
    return extension("claim_log").hull(steps, costs(fees))


def no_middle(p, w, c, loss, guard=1.0e-10):
    """High mass lost by hiding even one position, low chance of avoiding many.

    loss is the *original-order* amount lost for each single omission, computed
    by log_increments from the same feed. Costs can be unequal.
    """
    x = np.asarray(p, dtype=float)
    values = np.asarray(w, dtype=float)
    v = costs(c)
    a = np.asarray(loss, dtype=float)
    if (
        x.ndim != 2
        or len(v) != len(x)
        or a.shape != v.shape
        or values.shape != (x.shape[1],)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not np.all((0 <= x) & (x < 1))
        or not 0 <= guard < 1
    ):
        raise ValueError("Incompatible input")
    active = values * np.any(x > 0, axis=0)
    total = active.sum()
    if not total > 0:
        return Collapse(False, 0.0, 0, 0.0, 0.0, 0.0)
    price = int(v.sum())
    worst = a.min() / total
    minimum = v.min() / price
    if len(v) == 1:
        return Collapse(True, total, 0, worst, 0.0, minimum)
    # Smaller covered sets are protected by a product of transition probabilities.
    small = min(
        len(v) - 1, np.searchsorted(np.sort(v)[::-1].cumsum(), price * (worst - guard), side="left")
    )
    if small == len(v) - 1:
        return Collapse(True, total, int(small), worst, 0.0, minimum)
    terms = []
    for j in np.flatnonzero(active):
        k = np.partition(x[:, j], small)[: small + 1]
        terms.append(active[j] * np.exp(np.log1p(-k).sum()))
    high = float(sum(terms) / total)
    return Collapse(
        bool(high < minimum * (1.0 - guard)), total, int(small), worst, high, float(minimum)
    )


def diagnose(p, q, w, fees, order):
    z, a = log_increments(p, q, w, order)
    return z, no_middle(p, w, fees, a)

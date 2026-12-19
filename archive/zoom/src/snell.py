"""Causal price thresholds for a single ordered chain with signed rewards (sections 668–670)."""

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def tails(x):
    """The future values that remain reachable after following each rule."""
    t = np.asarray(x, float)
    require(t.ndim == 2 and np.isfinite(t).all() and (t >= 0).all(), "Expected nonnegative prices")
    return np.minimum.accumulate(t, axis=1)


class Loss:
    """One local conditional fit. Each row represents a whole recorded path."""

    def __init__(self, y, continuations, costs=None):
        self.target = np.asarray(y, dtype=float)
        self.n = len(self.target)
        self.a = tails(continuations)
        self.fees = (
            np.ones((self.n, 1 + self.a.shape[1])) if costs is None else np.asarray(costs, float)
        )
        require(
            self.n > 0
            and self.target.shape == (self.n,)
            and np.isfinite(self.target).all()
            and len(self.a) == self.n
            and self.fees.shape == (self.n, self.a.shape[1] + 1)
            and np.isfinite(self.fees).all()
            and (self.fees > 0).all(),
            "Invalid increments or prices",
        )
        self.current = self.fees[:, 0]
        self.future = self.fees[:, 1:]

    def values(self, z):
        z = np.broadcast_to(np.asarray(z, float), (self.n,))
        require(np.isfinite(z).all(), "Bad threshold")
        excess = np.maximum(0, self.a - z[:, None])
        return (0.5 * self.current * z - self.target) * z + 0.5 * (self.future * excess**2).sum(1)

    def gradient(self, z):
        z = np.broadcast_to(np.asarray(z, float), (self.n,))
        gap = self.a - z[:, None]
        return (
            self.current * z - self.target - (self.future * np.maximum(0, gap)).sum(1),
            self.current + (self.future * (gap > 0)).sum(1),
        )

    def constant(self, weights=None):
        """Unconstrained optimum. Clip when turning it into an executable price."""
        weights = np.ones(self.n) if weights is None else np.asarray(weights, float)
        require(
            weights.shape == (self.n,)
            and np.isfinite(weights).all()
            and np.min(weights) >= 0
            and weights.sum() > 0,
            "Bad weights",
        )
        lo = np.min(self.target / self.current)
        hi = max(np.max(self.target / self.current), np.max(self.a, initial=0))
        for _ in range(60):
            mid = (lo + hi) * 0.5
            if (self.gradient(mid)[0] * weights).sum() >= 0:
                hi = mid
            else:
                lo = mid
        return float((lo + hi) * 0.5)


def hindsight(y):
    """Max-min representation of descending slopes of the least concave majorant."""
    y = np.asarray(y, float)
    require(y.ndim == 2 and y.size and np.isfinite(y).all(), "Empty or invalid trajectory")
    m = y.shape[1]
    result = np.full_like(y, np.inf)
    for j in range(m):
        end = np.cumsum(y[:, j:], axis=1) / np.arange(1, m + 1 - j)
        best = np.maximum.accumulate(end[:, ::-1], axis=1)[:, ::-1]
        np.minimum(result[:, j:], best, out=result[:, j:])
    return np.maximum(result, 0)


def integrated(y, cutoffs):
    t = np.asarray(cutoffs, float)
    y = np.asarray(y, float)
    require(
        y.shape == t.shape and np.array_equal(t, tails(t)) and np.isfinite(y).all(),
        "Not an ordered price curve",
    )
    return np.sum(t * (y - 0.5 * t), axis=1)


def curve(y, cutoffs, prices):
    """Return mean work and mean net utility over unit-cost actions."""
    y, t, p = map(lambda x: np.asarray(x, float), (y, cutoffs, prices))
    require(
        y.shape == t.shape
        and np.array_equal(t, tails(t))
        and np.isfinite(y).all()
        and p.ndim == 1
        and p.size
        and (p >= 0).all()
        and np.isfinite(p).all(),
        "Invalid trajectory",
    )
    order = np.argsort(t.ravel(), kind="stable")
    k = np.searchsorted(t.ravel()[order], p, side="right")
    total = np.r_[np.cumsum(y.ravel()[order[::-1]])[::-1], 0]
    count = t.size - k
    return count / len(y), (total[k] - p * count) / len(y)


def forest(y, history, mass, fees=None, predicted=None):
    """Exact finite information test on grouped paths. Children cannot merge past histories."""
    y, mass = np.asarray(y, float), np.asarray(mass, float)
    history = np.asarray(history)
    require(
        y.ndim == 2
        and y.size
        and history.shape == y.shape
        and history.dtype.kind in "iu"
        and np.isfinite(y).all()
        and mass.shape == (len(y),)
        and np.min(mass) > 0
        and np.isclose(mass.sum(), 1, rtol=0, atol=1e-12),
        "Wrong forest or probability mass",
    )
    n, m = y.shape
    c = np.ones_like(y) if fees is None else np.asarray(fees, float)
    require(c.shape == (n, m) and np.isfinite(c).all() and (c > 0).all(), "Nonpositive charge")
    if predicted is None:
        z = np.zeros_like(y)
    else:
        z = np.asarray(predicted, float)
        require(z.shape == y.shape and np.isfinite(z).all() and (z >= 0).all(), "Bad proposed rule")
    err = np.zeros_like(y)
    for j in reversed(range(m)):
        for state in np.unique(history[:, j]):
            rows = history[:, j] == state
            require(
                (not j or np.unique(history[rows, j - 1]).size == 1)
                and np.ptp(c[rows, j]) == 0
                and np.ptp(z[rows, j]) == 0,
                "Information leak",
            )
            loss = Loss(y[rows, j], z[rows, j + 1 :], c[rows, j:])
            w = mass[rows]
            if predicted is None:
                z[rows, j] = max(0, loss.constant(w))
            value = z[rows, j][0]
            defect = -np.average(loss.gradient(value)[0], weights=w)
            err[rows, j] = defect if value > 0 else max(0, defect)
    return z, err


def tree_value(y, history, mass, p, fees):
    """Standard backward maximization at one price, independent of the threshold loss."""
    v = np.zeros(len(y))
    for j in reversed(range(y.shape[1])):
        for label in np.unique(history[:, j]):
            take = history[:, j] == label
            increment = y[take, j] - p * fees[take, j]
            v[take] = max(0, float(np.average(increment + v[take], weights=mass[take])))
    return float(mass @ v)

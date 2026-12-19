"""Empirical history trees. Each observed bin path uses its training-only probability mass."""

from dataclasses import dataclass

import numpy as np

from .stop_curve import constrain, solve


def gap(x):
    return x[..., 0].astype("d") - x[..., 1]


@dataclass
class Tree:
    bins: np.ndarray
    children: np.ndarray
    parent: np.ndarray
    work: np.ndarray
    benefit: np.ndarray
    remains: np.ndarray
    mass: float

    def curve(self):
        return solve(self.parent, self.benefit, self.work)

    def offers(self):
        return {
            "immediate": constrain(self.parent, self.benefit / self.work),
            "need": constrain(self.parent, self.remains / self.work),
            "curve": self.curve().offer,
        }

    def transitions(self):
        # A separate absorbing node for a missing edge of each observed state.
        # It carries that parent's remaining-need estimate at the moment of failure.
        m = len(self.parent)
        rel = self.children.copy()
        for i in range(len(rel)):
            rel[i, rel[i] < 0] = m + i
        return np.vstack([rel, np.broadcast_to((m + np.arange(m + 1))[:, None], rel.shape)])

    def extended(self, value):
        n = len(value)
        if n != len(self.parent):
            raise ValueError("Check fitted states")
        return np.r_[value, self.mass, self.remains / self.work]

    def predict(self, x):
        states, risk = self.visits(x)
        return {
            key: np.minimum.accumulate(self.extended(v)[states], axis=1)
            for key, v in self.offers().items()
        }, risk

    def visits(self, x):
        y = gap(x)
        if y.ndim != 2 or y.shape[1] != len(self.bins):
            raise ValueError("Check prefix matrix")
        n, m = y.shape
        table = self.transitions()
        active = np.zeros(n, "i")
        path = np.empty_like(y, dtype="i")
        for j in range(m):
            symbols = np.searchsorted(self.bins[j], y[:, j], "right")
            seen = table[active, symbols]
            path[:, j] = seen
            active = seen + 1
        return path, path >= len(self.parent)


def fit(x, next_, width):
    y = gap(x)
    n, m = y.shape
    if (
        type(width) is not int
        or width < 2
        or next_.shape != y.shape
        or np.any(next_ < 0)
        or np.any(next_.sum(1) > 1)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Check training trajectory")
    bins = np.quantile(y, np.arange(1, width) / width, axis=0).T
    active = np.zeros(n, "i")
    count = 0
    parent = []
    need = []
    fee = []
    benefit = []
    to = []
    left = np.cumsum(next_[:, ::-1], axis=1)[:, ::-1]
    for j in range(m):
        symbol = np.searchsorted(bins[j], y[:, j], "right")
        u, idx = np.unique(active * width + symbol, return_inverse=True)
        par = u // width
        child = count + np.arange(len(u))
        to.append((par, u % width, child))
        parent.append(par - 1)
        fee.append(np.bincount(idx))
        need.append(np.bincount(idx, weights=left[:, j]))
        benefit.append(np.bincount(idx, weights=next_[:, j]))
        active = child[idx] + 1
        count += len(u)
    links = np.full((count + 1, width), -1, "i")
    for p, s, d in to:
        links[p, s] = d
    return Tree(
        bins,
        links,
        np.concatenate(parent),
        np.concatenate(fee),
        np.concatenate(benefit),
        np.concatenate(need),
        float(left[:, 0].mean()),
    )

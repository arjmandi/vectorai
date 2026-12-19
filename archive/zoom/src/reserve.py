"""Balance the value of the next action against the shortfall that can still be recovered."""

from itertools import product

import numpy as np

from .snell import require, tails
from .snell_data import PREMIUM

EPS = 1e-4
OUTCOMES = ("protect", "teacher", "source")
NAMES = (
    *(mode + "_" + out for mode in ("raw", "log", "divide", "whole") for out in OUTCOMES),
    "current",
)
SPLIT = tuple(k for k in NAMES if k.startswith("log_") or k == "current")
KEYS = tuple(product(NAMES, range(len(PREMIUM))))


def gap(d, key, level):
    if key in ("protect", "teacher"):
        rewards = d.scores(key, level)
        result = rewards[:, [-1]] - rewards
    elif key == "source":
        a, b = PREMIUM[level]
        result = (1 + a * d.late + b * d.hard) * np.maximum(0, d.s[:, [-1]] - d.s)
    else:
        raise ValueError("Wrong reserve")
    require(
        result.shape == d.f.shape and np.min(result) >= 0 and not result[:, -1].any(),
        "End reward must dominate",
    )
    return result


def labels(d, name, level):
    require((name, level) in KEYS, "Unregistered target")
    if name == "current":
        return d.labels(name, level) + EPS
    form, key = name.split("_")
    y = gap(d, key, level)[:, :-1]
    if form == "raw":
        return y
    if form == "divide":
        return (y + EPS) / np.arange(8, 0, -1)
    return y + EPS


def positive(z):
    # The trained log prices are bounded away from these machine guards.
    return np.exp(np.clip(z, -70.0, 70.0))


class Balance:
    def __init__(self, d, future, log=False, fees=None):
        self.target = np.asarray(d, float)
        self.n = len(self.target)
        require(type(log) is bool, "Wrong link")
        self.log = log
        self.a = tails(future)
        self.fees = (
            np.ones((self.n, 1 + self.a.shape[1])) if fees is None else np.asarray(fees, float)
        )
        require(
            self.n > 0
            and self.target.shape == (self.n,)
            and np.isfinite(self.target).all()
            and len(self.a) == self.n
            and self.fees.shape == (self.n, self.a.shape[1] + 1)
            and np.isfinite(self.fees).all()
            and (self.fees > 0).all()
            and np.min(self.target) >= 0
            and (not log or np.min(self.target) > 0),
            "Malformed deficit, continuation or fee",
        )
        self.c = self.fees[:, 0]
        self.w = self.fees[:, 1:]

    def values(self, x):
        x = np.broadcast_to(np.asarray(x, float), (self.n,))
        require(np.isfinite(x).all(), "Bad threshold")
        if self.log:
            z = positive(x)
            log_a = np.log(np.where(self.a == 0, 1, self.a))
            terms = np.where(z[:, None] <= self.a, z[:, None], self.a * (1 + x[:, None] - log_a))
            return self.c * z - self.target * x + (self.w * terms).sum(1)
        terms = 0.5 * (x[:, None] ** 2 - np.maximum(x[:, None] - self.a, 0) ** 2)
        return 0.5 * self.c * x**2 - self.target * x + (self.w * terms).sum(1)

    def gradient(self, x):
        x = np.broadcast_to(np.asarray(x, float), (self.n,))
        z = positive(x) if self.log else x
        g = self.c * z - self.target + (self.w * np.minimum(self.a, z[:, None])).sum(1)
        h = self.c + (self.w * (self.a > z[:, None])).sum(1)
        return g, h * z if self.log else h

    def constant(self, weights=None):
        w = np.ones(self.n) if weights is None else np.asarray(weights, float)
        require(
            w.shape == (self.n,) and np.isfinite(w).all() and np.min(w) >= 0 and w.sum() > 0,
            "Invalid training weights",
        )
        reward = self.target @ w
        if reward == 0:
            return 0.0
        lo = reward / (self.fees.sum(1) @ w)
        hi = reward / (self.c @ w)
        if self.log:
            lo, hi = np.log([lo, hi])
            require(lo > -70 and hi < 70, "Log scale out of range")
        for _ in range(60):
            mid = (lo + hi) * 0.5
            if (self.gradient(mid)[0] * w).sum() >= 0:
                hi = mid
            else:
                lo = mid
        return float((lo + hi) * 0.5)


def residual(d, z, fees=None):
    """Sample counterpart of the conditional error of the balance equation."""
    z = np.asarray(z, float)
    d = np.asarray(d, float)
    fees = np.ones_like(z) if fees is None else np.asarray(fees, float)
    require(
        fees.shape == d.shape == z.shape
        and np.min(fees) > 0
        and d.ndim == 2
        and np.isfinite(fees).all()
        and np.isfinite(d).all()
        and np.min(d) >= 0,
        "Missing charge or loss",
    )
    return np.column_stack(
        [d[:, j] - (fees[:, j:] * tails(z[:, j:])).sum(1) for j in range(z.shape[1])]
    )


def forest(d, groups, mass, fees):
    d = np.asarray(d, float)
    require(
        d.ndim == 2 and np.max(np.abs(d[:, -1])) == 0 and np.min(d) >= 0, "Missing terminal state"
    )
    n, m = d.shape[0], d.shape[1] - 1
    z = np.zeros((n, m))
    require(
        groups.shape == fees.shape == z.shape and mass.shape == (n,) and np.min(mass) > 0,
        "Bad tree",
    )
    for j in reversed(range(m)):
        for address in np.unique(groups[:, j]):
            rows = groups[:, j] == address
            require(
                (not j or np.unique(groups[rows, j - 1]).size == 1) and np.ptp(fees[rows, j]) == 0,
                "History or cost not visible",
            )
            v = Balance(d[rows, j], z[rows, j + 1 :], fees=fees[rows, j:])
            z[rows, j] = v.constant(mass[rows])
    return z

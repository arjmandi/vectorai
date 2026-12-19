"""Reading decisions for a one-source question. Finite, calibrated signals."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sensor:
    other: np.ndarray
    true: np.ndarray
    utility: np.ndarray

    def __post_init__(self):
        a, b, g = self.other, self.true, self.utility
        if not (
            a.ndim == 1
            and a.shape == b.shape == g.shape
            and len(g)
            and np.isfinite(a + b + g).all()
            and (a > 0).all()
            and (b > 0).all()
            and abs(a.sum() - 1) < 1e-10
            and abs(b.sum() - 1) < 1e-10
            and (g >= 0).all()
            and (g <= 1).all()
        ):
            raise ValueError("Invalid sensor")

    @property
    def likelihood(self):
        return self.true / self.other


def profit(remaining, sensor, cost, best, mass, prune=True):
    """Unnormalized profit above stopping. An exact small-tree reference implementation."""
    p = np.asarray(remaining, dtype="d")
    a = sensor.other
    r = sensor.likelihood
    v = r * sensor.utility
    if not (
        np.isfinite(cost + mass + best)
        and p.ndim == 1
        and np.isfinite(p).all()
        and min(best, cost) >= 0
        and (p >= 0).all()
        and p.sum() <= mass + 1e-10
    ):
        raise ValueError("Invalid stopping state")

    def solve(i, top, z):
        if i == len(p):
            return 0.0
        if prune:
            # At any future step current top is a lower bound and at worst
            # every intervening candidate has lost all its probability mass.
            gap = np.maximum(0.0, p[i:, None] * v - top) @ a
            z_min = z - np.r_[0.0, np.cumsum(p[i:-1])]
            if np.all(gap <= cost * z_min):
                return 0.0
        take = -cost * z
        for outcome, w in enumerate(a):
            b = max(top, p[i] * v[outcome])
            take += w * ((b - top) + solve(i + 1, b, z + p[i] * (r[outcome] - 1)))
        return max(0.0, take)

    return solve(0, best, mass)


def choose(p, signals, sensor, cost, myopic=False):
    """The first read is compulsory. An unrevealed input is never used to decide to stop."""
    p = np.asarray(p, dtype="d")
    if len(p) < 1 or len(p) != len(signals) or cost < 0 or np.min(p) < 0 or p.sum() > 1.0 + 1e-10:
        raise ValueError("Invalid search")
    mass = 1.0
    value = -1.0
    win = -1
    r = sensor.likelihood
    for j, w in enumerate(p):
        if j:
            left = p[j : j + 1] if myopic else p[j:]
            if profit(left, sensor, cost, value, mass) <= 0:
                return win, j
        t = signals[j]
        mass += w * (r[t] - 1.0)
        gain = w * r[t] * sensor.utility[t]
        if gain > value:
            win = j
            value = gain
    return win, len(p)


def reservation(values, weights, cost):
    """Solve E[(X - z)+] = cost for every finite distribution, including negative z."""
    x = np.asarray(values, dtype="d")
    w = np.asarray(weights, dtype="d")
    if not (
        np.isfinite(cost)
        and cost >= 0
        and x.shape == w.shape
        and x.ndim
        and len(x)
        and np.isfinite(x + w).all()
        and (w > 0).all()
        and np.allclose(w.sum(-1), 1.0)
    ):
        raise ValueError("Bad reservation distribution")
    order = np.argsort(-x, axis=-1, kind="stable")
    v = np.take_along_axis(x, order, axis=-1)
    prob = np.take_along_axis(w, order, axis=-1)
    return ((np.cumsum(v * prob, axis=-1) - cost) / np.cumsum(prob, axis=-1)).max(-1)


def independent(p, signals, sensor, cost):
    """Independent-box comparator, also required to open at least one."""
    r = sensor.likelihood
    z = 1.0 + p[:, :, None] * (r - 1.0)
    value = p[:, :, None] * r * sensor.utility / z
    prob = sensor.other * z
    price = reservation(value, prob, cost)
    order = (-price).argsort(1, kind="stable")
    gain = np.take_along_axis(value, signals[:, :, None], axis=-1)[:, :, 0]
    prev = np.maximum.accumulate(np.take_along_axis(gain, order, axis=1), axis=1)
    n = 1 + (prev[:, :-1] < np.take_along_axis(price, order, axis=1)[:, 1:]).sum(1)
    ok = np.argsort(order, axis=1) < n[:, None]
    return np.where(ok, gain, -np.inf).argmax(1), n, ok

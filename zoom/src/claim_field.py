"""Conditional holding rates, Euler meshes and certified upper and lower coverage."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .claim_mask import Requirements


def euler(law, count):
    d = law.q - law.p
    a = law.p / (1 - d)
    m = index(count)
    if m <= 0 or isinstance(count, (bool, np.bool_)):
        raise ValueError("Positive mesh count required")
    with np.errstate(divide="ignore"):
        rate = -np.log(d)
        # Exact solution of the *discretized* system. Avoid per-step rounding at large m.
        live = rate < m
        keep = np.zeros_like(d)
        keep[live] = np.exp(m * np.log1p(-rate[live] / m))
    lo = np.minimum(keep, d)
    z = a * (1 - lo)
    x = np.minimum(z + lo, np.nextafter(1.0, 0.0))
    z = np.minimum(z, x)
    v = Requirements(z, x, law.cost)
    eps = np.maximum(abs(z - law.p), abs(x - law.q))
    with np.errstate(divide="ignore"):
        tail = -np.expm1(np.log1p(-eps).sum())
    return v, tail, int(np.sum(~live & (d != 0)))


def ordered(a, b):
    if not np.array_equal(a.cost, b.cost):
        raise ValueError("Different offers")
    return tuple(Requirements(f(a.p, b.p), f(a.q, b.q), a.cost) for f in (np.maximum, np.minimum))


@dataclass
class Certificate:
    steps: int
    decisions: np.ndarray
    low: np.ndarray
    high: np.ndarray
    regret: np.ndarray
    coupling: float
    resets: int


def certify(law, steps, caps, lock=None):
    v, eps, resets = euler(law, steps)
    upper_policy = v.best(caps, lock)
    lower, upper = ordered(law, v)
    high = np.exp(upper.best(caps, lock).log_mass)
    low = np.exp(lower.evidence(upper_policy.shown))
    regret = np.minimum(2 * eps, np.maximum(0.0, high - low))
    return Certificate(steps, upper_policy.shown, low, high, regret, eps, resets)

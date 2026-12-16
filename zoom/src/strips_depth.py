"""Positive quadrature in log odds with bounds independent of the number of sites."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit

from .native import extension
from .scatter import gauss

TOL = 1e-11


@dataclass(frozen=True)
class Grid:
    t: np.ndarray
    weights: np.ndarray
    step: float
    height: float
    sides: int
    rank: int
    alias: float
    tails: float

    @property
    def bound(self):
        return self.alias + self.tails


@lru_cache(maxsize=32)
def logistic(tol=TOL, rank=1):
    """Bound per unit of d_1 q times absolute variation. No renormalization."""
    if not (1e-14 <= tol < 1) or not isinstance(rank, int) or not 1 <= rank <= 4096:
        raise ValueError("Check rank and tolerance")
    pi = math.pi

    def shape(d):
        penalty = 0.0 if rank == 1 else -(rank - 1) * math.log(math.cos(d))
        target = math.log(2 * pi / tol) + penalty
        h = 2 * pi * d / (target + math.log1p(math.exp(-target)))
        return h, d, penalty

    if rank == 1:
        h, d, penalty = shape(pi / 2)
    else:
        h, d, penalty = max(shape(pi * j / 1024) for j in range(1, 512))
    m = math.ceil(math.log(4 / tol) / h)
    z = np.arange(-m, m + 1, dtype=float) * h
    t = expit(z)
    weights = h * t * expit(-z)
    z0 = 2 * pi * d / h
    alias = pi * math.exp(penalty - z0) / (-math.expm1(-z0))
    tails = 2 * h * math.exp(-(m + 1) * h) / (-math.expm1(-h))
    if alias + tails > tol or weights.min() <= 0:
        raise ArithmeticError("Invalid quadrature construction")
    t.flags.writeable = weights.flags.writeable = False
    return Grid(t, weights, h, d, m, rank, alias, tails)


def nodes(method, n):
    if method == "initial":
        return np.zeros(1), np.ones(1)
    if method in ("five", "fast_five"):
        return gauss(5)
    if method in ("sinc", "fast_sinc"):
        rule = logistic()
        return rule.t, rule.weights
    if method == "full":
        return gauss((n + 1) // 2)
    raise ValueError("Unknown sampling rule")


def sweep(args, nodes, weights, tail=0.0):
    q, a, v, p, fixed = args
    if np.asarray(fixed).dtype != bool:
        raise ValueError("Check frozen mask")
    out, info = extension("strips_depth").integrate(
        *[np.ascontiguousarray(y, "d") for y in (q, a, v, p)],
        np.ascontiguousarray(fixed, bool),
        np.ascontiguousarray(nodes, "d"),
        np.ascontiguousarray(weights, "d"),
        float(tail),
    )
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite prices")
    return out, info


def integrate(args, method):
    t, w = nodes(method, len(args[0]))
    return sweep(args, t, w, TOL if method.startswith("fast_") else 0.0)


def magnitude(args):
    q, a, v, p, fixed = args
    return np.where(fixed, 0.0, q * np.sum(np.abs(v - a[:, None]) * p, axis=1))

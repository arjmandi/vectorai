"""Positive rules with an absolute error budget for a complete price vector.

The bounds use real arithmetic. Accuracy in binary64 is checked separately.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit

from .native import extension
from .strips_depth import sweep

TOL = 1e-11


@dataclass(frozen=True)
class Plan:
    n: int
    rank: int
    tol: float
    depth: float
    spacing: float
    tail: int
    central: int
    moment: int
    alias: float
    omission: float
    moment_error: float
    x: np.ndarray
    rest: np.ndarray
    weights: np.ndarray
    error_check: float

    @property
    def bound(self):
        return self.alias + self.omission + self.moment_error

    @property
    def cut(self):
        if self.rank != 1:
            raise ValueError("This lower score cutoff requires rank one")
        return 0.1 * self.tol / self.n


def _shape(rank, tol, depth):
    c = math.cos(depth / 2)
    r = math.cos(depth)
    a = c * r / rank
    logb = math.log(2) + a - math.log(a) - 2 * math.log(c)
    if rank > 1:
        logb += (1 - rank) * math.log(r * (1 - 1 / rank))
    h = 2 * math.pi * depth / np.logaddexp(0.0, logb + math.log(5 / tol))
    exponent = 2 * math.pi * depth / h
    error = 2 * math.exp(logb - exponent) / (-math.expm1(-exponent))
    return float(h), depth, error


@lru_cache(maxsize=256)
def geometry(rank, tol):
    return max(_shape(rank, tol, math.pi * j / 1024) for j in range(1, 512))


def optimize(n, rank, h, limit, tolerance):
    """Minimize the total number with the conservative falling power n^l."""
    best = (limit, 0, limit, 0.0)
    factor = 1 if rank == 1 else 2
    for k in range(1, min(32, limit - 1) + 1):
        # W <= exp(-mh), T <= exp(-(m+1)h). The bound decreases in m.
        r = 2 * k
        if r >= n:
            m, err = 0, 0.0
        else:
            c = math.log(8 * n) + r * (math.log(n * factor / 4) - h) - math.lgamma(r + 1)
            m = max(0, math.ceil((c - math.log(tolerance)) / ((r + 1) * h)))
            err = math.exp(c - (r + 1) * h * m)
        if m + k < limit:
            best = min(best, (m + k, k, m, err))
    _, k, m, err = best
    return m, k, err


def compress(points, mass, k):
    """Gaussian rule of a finite positive measure, using a symmetric Jacobi matrix."""
    if k <= 0 or k >= len(points) or points.min() < 0 or mass.min() <= 0 or points.max() <= 0:
        raise ValueError("Expected a positive measure with more atoms than requested")
    scale = points.max()
    x = points / scale
    total = mass.sum()
    vec = np.sqrt(mass / total)
    previous = np.zeros_like(vec)
    beta = 0.0
    tri = np.zeros((k, k))
    for j in range(k):
        a = vec * x
        alpha = vec @ a
        tri[j, j] = alpha
        if j + 1 == k:
            break
        w = (a - alpha * vec) - beta * previous
        beta = float(np.linalg.norm(w))
        if not beta > 0:
            raise ArithmeticError("Discrete recurrence stopped early")
        previous, vec = vec, w / beta
        tri[j, j + 1] = tri[j + 1, j] = beta
    p, vectors = np.linalg.eigh(tri)
    u = vectors[0] ** 2 * total
    if not (p.min() > 0 and p.max() <= 1 + 1e-13 and np.all(u > 0)):
        raise ArithmeticError("Invalid discrete quadrature")
    err = max(abs((x**i) @ mass - (p**i) @ u) / total for i in range(2 * k))
    if err > 5e-14:
        raise ArithmeticError("Lost a discrete moment")
    return p * scale, u, float(err)


@lru_cache(maxsize=512)
def rule(n, tol=TOL, rank=1, packed=True):
    if (
        type(n) is not int
        or not 1 <= n <= (1 << 60)
        or type(rank) is not int
        or not 1 <= rank <= 128
        or not 1e-14 <= tol <= 0.1
        or type(packed) is not bool
    ):
        raise ValueError("Check count, tolerance and rank")
    h, depth, alias = geometry(rank, tol)
    length = math.ceil(math.log(10 * n / tol) / h)
    omission = 2 * n * h * math.exp(-(length + 1) * h) / (-math.expm1(-h))
    m, k, err = optimize(n, rank, h, length, 0.2 * tol) if packed else (length, 0, 0.0)
    x = expit(-h * np.arange(1, length + 1))
    w = h * x * (1 - x)
    check = 0.0
    if k:
        z, u, check = compress(x[m:], w[m:], k)
        x = np.r_[x[:m], z[::-1]]
        w = np.r_[w[:m], u[::-1]]
    # Both directions are stored so very small 1-t can be supplied exactly as calculated.
    points = np.r_[x[::-1], 0.5, 1 - x]
    other = points[::-1].copy()
    weights = np.r_[w[::-1], h / 4, w]
    if (
        min(points) < 0
        or max(points) > 1
        or (np.diff(points) < 0).any()
        or min(weights) <= 0
        or not 0 < weights.sum() < 2
        or not (alias + omission + err) <= 0.801 * tol
    ):
        raise ArithmeticError("Invalid aggregated grid")
    for data in (points, other, weights):
        data.flags.writeable = False
    return Plan(
        n, rank, tol, depth, h, length, m, k, alias, omission, err, points, other, weights, check
    )


def integrate(args, plan, stable):
    if plan.rank != 1 or len(args[0]) != plan.n:
        raise ValueError("The fast height sweep needs one maximum and matching length")
    if not stable:
        return sweep(args, plan.x, plan.weights, plan.cut)
    q, a, v, p, fixed = args
    if np.asarray(fixed).dtype != bool:
        raise ValueError("Check frozen flags")
    values, info = extension("shore").integrate(
        *[np.ascontiguousarray(y, "d") for y in (q, a, v, p)],
        np.ascontiguousarray(fixed, bool),
        plan.x,
        plan.rest,
        plan.weights,
        plan.cut,
    )
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite stable answer")
    return values, info

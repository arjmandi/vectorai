"""The effects of replacing a prefix on every possible continuation. Theory §§579–582."""

from dataclasses import dataclass
from math import atanh, isfinite, log, sqrt, tanh

import numpy as np


def data(original, center):
    y = np.asarray(original, dtype=float)
    c = np.broadcast_to(np.asarray(center, dtype=float), y.shape)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all() or not np.isfinite(c).all():
        raise ValueError("Expected finite vectors")
    return y, c


def validate(ratio, radius):
    if not 0 < ratio < float("inf") or not 0 <= radius < float("inf"):
        raise ValueError("Check mass ratio and outside radius")


def worst_at(original, replacement, ratio, center, radius, outside):
    """Exact maximization over a ball for each fixed outside fraction of the full mass."""
    validate(ratio, radius)
    y, c = data(original, center)
    z = np.asarray(replacement, dtype=float)
    s = np.asarray(outside, dtype=float)
    if z.shape != y.shape or not np.isfinite(z).all() or not np.all((s >= 0) & (s <= 1)):
        raise ValueError("Check replacement and fractions")
    h = ratio * (1 - s) / (ratio * (1 - s) + s)
    g = (1 - s) - h
    return (
        np.linalg.norm(h[..., None] * (z - y) - g[..., None] * (y - c), axis=-1) + abs(g) * radius
    )


def interval(distance, ratio, radius, tolerance):
    validate(ratio, radius)
    if not 0 <= distance < float("inf") or not 0 <= tolerance < float("inf"):
        raise ValueError("Check displacement and tolerance")
    a = 1 / ratio - 1
    k = sqrt(tolerance / ratio)

    def peak(d):
        return max(0.0, sqrt(max(0.0, abs(a) * radius + a * d)) - k) ** 2

    return peak(distance) - tolerance, tolerance - peak(-distance)


def optimum(original, ratio, center, radius):
    """Displacement and risk with one unconstrained replacement vector for this row."""
    validate(ratio, radius)
    y, c = data(original, center)
    d = float(np.linalg.norm(y - c))
    lo = 0.0
    hi = (d + radius) * tanh(abs(log(ratio)) / 4.0)
    if not isfinite(hi):
        raise ValueError("Scale inputs before solving")
    if hi == 0:
        return y.copy(), 0.0
    for _ in range(72):
        t = 0.5 * (lo + hi)
        left, right = interval(d, ratio, radius, t)
        if left <= right:
            hi = t
        else:
            lo = t
    left, right = interval(d, ratio, radius, hi)
    return (y + 0.5 * (left + right) * (y - c) / d if d else y.copy()), hi


@dataclass(frozen=True)
class Share:
    weights: np.ndarray
    dual: np.ndarray
    relative: float
    lower: float
    log_error: float
    error: float


def minimax_share(probabilities):
    """One LP. Rows refer to the unmodified interior softmax. No immutable additive part."""
    from scipy.optimize import linprog

    p = np.asarray(probabilities, dtype=float)
    if (
        p.ndim != 2
        or not p.size
        or np.any(p <= 0)
        or not np.isfinite(p).all()
        or np.max(p.sum(1)) > 1 + 1e-10
    ):
        raise ValueError("Expected positive subprobabilities")
    n, m = p.shape
    scale = p.max(axis=0)
    s = p / scale
    rhs = np.r_[np.ones(n), -np.ones(n)]
    matrix = np.column_stack((np.vstack((s, -s)), -np.ones(2 * n)))
    result = linprog(np.r_[np.zeros(m), 1.0], A_ub=matrix, b_ub=rhs, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    w = result.x[:m] / scale
    dual = result.ineqlin.marginals[:n] - result.ineqlin.marginals[n:]
    lower = float(dual.sum())
    values = p @ w
    high, low = float(max(values)), float(min(values))
    err = max(abs(high - 1), abs(low - 1))
    if (
        np.max(s.T @ dual) > 2e-7
        or np.sum(abs(dual)) > 1 + 2e-7
        or min(w) < 0
        or not err < 1
        or abs(err - lower) > 2e-7
    ):
        raise ArithmeticError("Unresolved primal-dual gap")
    ell = atanh(err)
    return Share(w / sqrt(high * low), dual, err, lower, ell, tanh(ell / 4))


def moments(ratio):
    """A and D for the uniform external share. Evaluate near the removable singularity by series."""
    r = np.asarray(ratio, dtype=np.float64)
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("Expected a positive finite ratio")
    a, d = (np.empty_like(r) for _ in range(2))
    small = r < 2 / 3
    x = r[small]
    a[small] = x * (1 - x**2 + 2 * x * np.log(x)) / (1 - x) ** 3
    d[small] = x * (-np.log(x) - 1.5 + 2 * x - 0.5 * x**2) / (1 - x) ** 3
    large = r > 2
    t = 1 / r[large]
    a[large] = (t**2 - 1 - 2 * t * np.log(t)) / (t - 1) ** 3
    d[large] = (t**2 * np.log(t) - 1.5 * t**2 + 2 * t - 0.5) / (t - 1) ** 3
    mask = ~(small | large)
    t = 1 - 1 / r[mask]
    av, dv = np.zeros_like(t), np.zeros_like(t)
    for j in range(53, -1, -1):
        u = 2.0 / ((j + 1) * (j + 2) * (j + 3))
        av, dv = t * av + u * (j + 1), t * dv + u
    a[mask], d[mask] = av, dv
    return a, d


def risk(original, replacement, ratios, center, variance=0.0):
    """One integrated squared error per row. Intended for aggregate numerical diagnostics."""
    y = np.asarray(original, dtype=float)
    c = np.broadcast_to(np.asarray(center, dtype=float), y.shape)
    z = np.asarray(replacement, dtype=float)
    v = np.asarray(variance, dtype=float)
    a, d = moments(ratios)
    if (
        y.ndim < 1
        or z.shape != y.shape
        or a.shape != y.shape[:-1]
        or not np.all(v >= 0)
        or not all(np.isfinite(x).all() for x in (y, z, c, v))
    ):
        raise ValueError("Expected finite aligned rows")
    below = y - c
    delta = (z - c) - (d / a)[..., None] * below
    return (
        a * (delta**2).sum(-1)
        + np.maximum(1 / 3 - d**2 / a, 0) * (below**2).sum(-1)
        + np.maximum(a - 2 * d + 1 / 3, 0) * v
    )


def value_fit(prob, base, original, ratios, center, prior, ridge, outside=None):
    """Ridge projection of a continuum (or equally weighted finite list) onto shared values."""
    h, b, y, c, u = (np.asarray(x, dtype=float) for x in (prob, base, original, center, prior))
    if (
        h.ndim != 2
        or y.ndim != 2
        or y.shape != b.shape
        or len(y) != len(h)
        or u.shape != (h.shape[1], y.shape[1])
        or not 0 < ridge < float("inf")
        or not all(np.isfinite(x).all() for x in (h, b, y, c, u))
    ):
        raise ValueError("Inconsistent rows or penalty")
    a, d = moments(ratios)
    if a.shape != (len(h),):
        raise ValueError("Mismatched ratios")
    if outside is not None:
        s = np.asarray(outside, dtype=float)
        if s.ndim != 1 or not len(s) or not np.all((s >= 0) & (s <= 1)) or min(s) == 1:
            raise ValueError("Empty mixture")
        r = np.asarray(ratios)[:, None]
        g = r * (1 - s) / (r * (1 - s) + s)
        a, d = (g * g).mean(1), (g * (1 - s)).mean(1)
    target = c + (d / a)[:, None] * (y - c)
    ht = (a[:, None] * h).T
    return u + np.linalg.solve(ht @ h + ridge * np.eye(len(u)), ht @ (target - b - h @ u))

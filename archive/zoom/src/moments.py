"""Finite reciprocal-kernel certificates for support counts ranging from two to D."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi

from .support import field, optimum, order_matrix, path_value


@dataclass
class Weights:
    x: np.ndarray
    mat: np.ndarray
    floor: np.ndarray
    ceil: np.ndarray

    def apply(self, law):
        return field(law, self.x)[0] @ self.mat

    def bounds(self, value):
        return value / self.ceil, value / self.floor


def jacobi(n):
    x, w = roots_jacobi(n, 0.0, 2.0)
    return (x + 1.0) * 0.5, w * 0.125


def calibrate(d, k, n):
    # Positive weights for the reference measure x^2 dx. q=M+k-3 runs from zero
    # to d+k-3. Bound checking below uses the actual fitted floating coefficients.
    q = np.arange(d + k - 2, dtype="d")[:, None]
    if len(q) > 256:
        j = np.unique(np.geomspace(1.0, len(q), 256).round().astype(int)) - 1
        q = q[j]

    def objective(z):
        rate = np.exp(z[:n])
        v = (q + 3.0) * np.exp(z[n:] - q * rate)
        return v.sum(1) - 1.0

    def derivative(z):
        rate = np.exp(z[:n])
        v = (q + 3.0) * np.exp(z[n:] - q * rate)
        return np.hstack([-q * rate * v, v])

    x, w = jacobi(n)
    z = np.log(np.r_[-np.log(x), w])
    if d + k >= 40 and n > 1:
        steps = np.geomspace(0.9, 1.0 / (d + k), n)
        widths = np.gradient(-steps)
        z = np.log(np.r_[steps, np.maximum(widths * np.exp(-3.0 * steps), 1.0e-10)])
    fit = least_squares(
        objective,
        z,
        jac=derivative,
        bounds=(-36.0, 5.0),
        ftol=1.0e-12,
        gtol=1.0e-13,
        xtol=1.0e-13,
        max_nfev=170,
    )
    x, w = np.exp(-np.exp(fit.x[:n])), np.exp(fit.x[n:])
    return x, w


def bound(d, k, x, w):
    if (
        d < 2
        or k < 1
        or x.shape != w.shape
        or x.ndim != 1
        or not len(x)
        or not np.isfinite(x + w).all()
        or np.any((x <= 0) | (x > 1))
        or np.any(w <= 0)
    ):
        raise ValueError("Invalid measurement rule")
    q = np.arange(d + k - 2)
    # A finite check covers every possible support count, including unobserved values.
    ratio = np.empty(len(q))
    for start in range(0, len(q), 16384):
        ii = slice(start, start + 16384)
        ratio[ii] = (q[ii] + 3.0) * (np.power(x[None, :], q[ii, None]) @ w)
    window = np.lib.stride_tricks.sliding_window_view(ratio, d - 1)
    lo, hi = window.min(1), window.max(1)
    if np.min(lo) <= 0:
        raise ArithmeticError("Inconclusive envelope")
    a = 2 * w[:, None] * x[:, None] ** (np.arange(k) - 2.0)
    return Weights(x, a, lo, hi)


@lru_cache(maxsize=2048)
def rule(d, k, n=0, kind="fit"):
    degree = (d + k - 1) // 2
    if n == 0 or n >= degree:
        return bound(d, k, *jacobi(degree))
    if kind == "jacobi":
        x, w = jacobi(n)
    elif kind == "fit":
        x, w = calibrate(d, k, n)
    else:
        raise ValueError(kind)
    return bound(d, k, x, w)


def separated(low, high, guard=2.0e-11):
    """Sufficient strict certificate of every independent prefix and the stopping level."""
    _, k = low.shape
    if low.shape != high.shape or np.any(low > high + guard) or k > len(low):
        raise ValueError("Invalid interval")
    path = []
    for j in range(k):
        ids = np.argsort(-low[:, j], kind="stable")[: j + 1]
        ok = np.ones(len(low), bool)
        ok[ids] = False
        if ok.any() and low[ids[-1], j] <= high[ok, j].max() + guard:
            return None
        new = set(ids) - set(path)
        if len(new) != 1:
            return None
        path.append(int(new.pop()))
    lo = path_value(low, path)
    hi = path_value(high, path)
    stop = int(lo.argmax())
    hi[stop] = -np.inf
    if lo[stop] <= hi.max() + k * guard:
        return None
    return np.array(path), stop + 1


def decision(v):
    seq = optimum(order_matrix(v))
    return seq, int(path_value(v, seq).argmax()) + 1

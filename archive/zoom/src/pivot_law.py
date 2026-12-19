"""Conditional evidence models and projections onto two different consistency constraints."""

from dataclasses import dataclass

import numpy as np

from .native import extension


def prepare(prior, z, gain=1.0, power=1.0):
    x = np.asarray(prior, "d")
    y = np.asarray(z, "d")
    if (
        x.ndim != 2
        or not x.size
        or not 2 <= x.shape[1] <= 1024
        or y.shape != (*x.shape, x.shape[1])
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not 0 < power <= 10
        or not 0 <= gain <= 5
    ):
        raise ValueError("Check prior and pair logits")
    first = x[:, None, :]
    field = first + gain * (y - first)
    field = field.copy()
    i = np.arange(x.shape[1])
    field[:, i, i] = -np.inf
    w = np.exp(np.maximum(-26.0, power * (x - x.max(1, keepdims=True))))
    v = np.exp(np.maximum(-26.0, power * (field - field.max(2, keepdims=True))))
    v[:, i, i] = 0.0
    return w, v


def affinity(coef, weight, r):
    """Absorb each positive vertex factor into its r-1 incident pairs."""
    c = np.asarray(coef, "d")
    v = np.asarray(weight, "d")
    if (
        type(r) is not int
        or r not in (2, 3, 4)
        or c.ndim != 2
        or v.shape != (*c.shape, c.shape[1])
        or not np.isfinite(c).all()
        or c.min() <= 0
        or v.min() < 0
        or not np.isfinite(v).all()
    ):
        raise ValueError("Bad conditional coefficients")
    node = c ** (1 / (r * (r - 1)))
    return (v * v.transpose(0, 2, 1)) ** (1 / r) * node[:, :, None] * node[:, None, :]


@dataclass
class Agreement:
    law: np.ndarray
    trace: np.ndarray
    coef: np.ndarray
    adjusted: np.ndarray


def balance(w, v, r, times=(0,), keep=False):
    a = np.asarray(times)
    if (
        a.ndim != 1
        or a.dtype.kind not in "iu"
        or not len(a)
        or a.min() < 0
        or a.max() > 4096
        or np.any(a[1:] <= a[:-1])
        or type(r) is not int
    ):
        raise ValueError("Check requested solver times")
    x = Agreement(*extension("pivot_law").balance(w, v, r, a.astype("i"), keep))
    if (
        not np.isfinite(x.law).all()
        or x.law.min() <= 0
        or np.max(abs(x.law.sum(2) - 1.0)) > 1.0e-10
        or not np.isfinite(x.trace).all()
        or np.any(x.trace[:, 1:, 0] > x.trace[:, :-1, 0] + 1.0e-11)
    ):
        raise ArithmeticError("Inconsistent edge projection")
    return x


def geometric(coef, v, r):
    h = affinity(coef, v, r)
    g = extension("pivot_law").clique(h, r)
    if not np.isfinite(g).all() or np.min(g) <= 0 or (g.sum(1) > 1 + 2.0e-10).any():
        raise ArithmeticError("Invalid projected probabilities")
    return g


def mixture(first, conditional, shape, gain=1.0, power=1.0, steps=(0,), exact=True):
    """Average lists on expected share and retain the full joint normalizer as a control."""
    w, v = prepare(first, conditional, gain, power)
    p = np.asarray(shape, "d")
    if (
        p.shape != (len(w), 4)
        or np.any(p < 0.0)
        or not np.isfinite(p).all()
        or np.max(abs(p.sum(1) - 1)) > 1.0e-7
        or w.shape[1] < 4
    ):
        raise ValueError("Missing or invalid count predictions")
    simple = w / w.sum(1, keepdims=True)
    names = [f"round_{t}" for t in steps] + (["joint", "per_size"] if exact else [])
    result = {name: p[:, 0:1] * simple for name in names}
    trace = {}
    for r in range(2, 5):
        a = balance(w, v, r, steps)
        w0 = p[:, r - 1 : r]
        for i, k in enumerate(steps):
            result[f"round_{k}"] += w0 * a.law[:, i]
        trace[r] = a.trace
        if exact:
            g = geometric(a.coef, v, r)
            result["joint"] += w0 * g
            result["per_size"] += w0 * g / g.sum(1, keepdims=True)
            if np.any(g.sum(1) > a.trace[:, -1, 0] + 1.0e-10):
                raise ArithmeticError("Expected geometric mass below pair optimum")
    for x in result.values():
        x /= x.sum(1, keepdims=True)
    return result, trace

"""Independent local implementation of a highest-attention reference and its controls."""

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_cache import Bank
from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .folio_fit import Fit, Rows, f32, finish, mass, take, tile
from .orbit_fit import angular


def least_squares(a, y):
    """LAPACK QR (or LQ) solve in float32. Report rank-revealing fallbacks."""
    from scipy.linalg import lstsq
    from scipy.linalg.lapack import sgels

    if (
        a.ndim != 2
        or y.ndim != 2
        or len(a) != len(y)
        or min(*a.shape, *y.shape) < 1
        or not np.isfinite(a).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid least squares inputs")
    m, n = a.shape
    rhs = np.zeros((max(m, n), y.shape[1]), dtype=np.float32, order="F")
    rhs[:m] = y
    factor, solved, info = sgels(
        np.array(a, dtype=np.float32, order="F", copy=True), rhs, overwrite_a=1, overwrite_b=1
    )
    if info == 0 and np.isfinite(solved[:n]).all() and np.min(np.abs(factor.diagonal())) > 0:
        return np.ascontiguousarray(solved[:n]), 0
    value = lstsq(a, y, lapack_driver="gelsy")[0]
    if not np.isfinite(value).all():
        raise ArithmeticError("No finite least-squares fit")
    return value.astype("f"), 1


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-12)


def reference(p, y, peak, seed):
    """Mass relative to the row maximum. Two projected gradients and a fresh value regression."""
    if p.ndim != 2 or peak.shape != (p.shape[0], 1) or np.any(peak <= 0):
        raise ValueError("One positive maximum probability per query")
    a = np.asarray(p / peak, dtype=np.float32)
    target = np.asarray(1.0 / peak, dtype=np.float32)
    before, one = least_squares(a, target)
    lo, hi = math.exp(-3), math.exp(3)
    w = np.clip(before, lo, hi)
    u = unit(np.random.default_rng(seed).standard_normal((a.shape[1], 1)).astype("f"))
    for _ in range(3):
        v = unit(a @ u)
        u = unit(a.T @ v)
    lip = max(float(np.sum((a @ u) ** 2)), 1e-6)
    for _ in range(2):
        w = np.clip(w - (a.T @ (a @ w - target)) / lip, lo, hi)
    c = np.asarray(p * w.T, dtype=np.float32)
    denom = c.sum(1, keepdims=True)
    if np.min(denom) <= 0:
        raise ArithmeticError("Lost probability in retained subset")
    values, two = least_squares(c / denom, y)
    return w, values, one + two


def scores(q, k, limit=128, step=0.0):
    """Expected p squared, optionally with its angular derivative energy. Root preserves rank."""
    if not (math.isfinite(step) and step >= 0):
        raise ValueError("Invalid derivative scale")
    grad = iter(tile(angular(q), k, limit)) if step else None
    r = mx.zeros(k.shape[:2], dtype=mx.float32)
    for x in tile(q, k, limit):
        p = mx.softmax(x, axis=-1)
        part = p * p
        if grad is not None:
            g = next(grad)
            d = p * (g - (g * p).sum(-1, keepdims=True))
            part = part + step**2 * d * d
        r = r + part.sum(1)
        mx.eval(r)
    return r / q.shape[1]


def observe(q, k, v, indices, derivative=False, limit=128):
    """Return full response, the selected columns, and the full maximum probability."""
    grad = iter(tile(angular(q), k, limit)) if derivative else None
    values = f32(v)
    fields = []
    for x in tile(q, k, limit):
        p = mx.softmax(x, axis=-1)
        cols = mx.take_along_axis(p, indices[:, None, :], axis=2)
        row = [p.max(-1, keepdims=True), cols, p @ values]
        if derivative:
            g = next(grad)
            d = p * (g - (g * p).sum(-1, keepdims=True))
            row.extend([mx.take_along_axis(d, indices[:, None, :], axis=2), d @ values])
        mx.eval(row)
        fields.append(row)
    peak, *data = [mx.concatenate(parts, axis=1) for parts in zip(*fields, strict=True)]
    mx.eval(peak, data)
    return peak, Rows(*data)


def choose(energy, cap):
    if energy.ndim != 2 or cap < 1 or cap > energy.shape[1]:
        raise ValueError("Selection beyond available keys")
    j = mx.argsort(-energy, axis=1)[:, :cap]
    e = mx.take_along_axis(energy, j, axis=1)
    mx.eval(j, e)
    return j, np.array(e, dtype=float)


@dataclass(frozen=True)
class Head:
    key: mx.array
    value: mx.array
    weight: mx.array

    def __post_init__(self):
        if (
            self.key.ndim != 2
            or self.key.shape != self.value.shape
            or self.weight.shape != self.key.shape[:1]
            or self.value.dtype != self.key.dtype
            or self.weight.dtype != mx.float32
        ):
            raise ValueError("Invalid head")


def crop(rows, h, n):
    return Rows(
        *(
            None if x is None else x[h : h + 1, :, :n] if take_col else x[h : h + 1]
            for take_col, x in zip(
                (True, False, True, False), (rows.p, rows.y, rows.dp, rows.dy), strict=True
            )
        )
    )


def store_head(bank: Bank, idx, k, v, bias):
    def boundary(original, middle):
        return mx.concatenate(
            [original[idx, :KEEP_LEFT], middle, original[idx, -KEEP_RIGHT:]], axis=0
        )

    z = mx.concatenate([mx.zeros((KEEP_LEFT,)), bias, mx.zeros((KEEP_RIGHT,))])
    return Head(boundary(bank.key, k), boundary(bank.value, v), z)


def fit_heads(bank, q, order, budget, method, seed, limit=128, step=0.5):
    k, v = bank.interior()
    size = max(budget)
    if (
        len(budget) != k.shape[0]
        or size > order.shape[1]
        or min(budget) < 1
        or method not in ("reference", "relative", "slope", "raw")
    ):
        raise ValueError("Unknown algorithm or missing keys")
    j = order[:, :size]
    keys = take(k, j)
    values = take(v, j)
    record = None
    if method != "raw":
        peaks, record = observe(q, k, v, j, method == "slope", limit)
    else:
        mx.eval(keys, values)
    heads = []
    fallbacks = 0
    for h, n in enumerate(budget):
        keep = keys[h, :n]
        anchor = values[h : h + 1, :n]
        if method == "raw":
            beta = mx.zeros((n,))
            result = anchor[0]
        elif method == "reference":
            w, val, count = reference(
                np.array(record.p[h, :, :n]), np.array(record.y[h]), np.array(peaks[h]), seed + h
            )
            result = mx.array(val, dtype=v.dtype)
            beta = mx.array(np.log(w[:, 0]), dtype=mx.float32)
            fallbacks += count
        else:
            fit = Fit("slope" if method == "slope" else "response", step=step)
            r = crop(record, h, n)
            c = mass(r, fit)
            result = finish(r, c, anchor, fit)[0]
            beta = mx.log(c[0, :, 0])
        entry = store_head(bank, h, keep, result, beta)
        heads.append(entry)
    mx.eval([(b.key, b.value, b.weight) for b in heads])
    return heads, fallbacks

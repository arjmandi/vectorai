"""Known boundaries and a distribution of mass on words that have not arrived yet."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_data import KEEP_LEFT, KEEP_RIGHT
from .folio_fit import Fit, addresses, f32, finish, mass, rankings, take, tile, tr
from .orbit_first import original, prototypes
from .orbit_fit import samples, transport
from .seam_law import moments

METHODS = ("interior", "story", "uniform", "zero", "half", "four", "robust")


def robust(ratio, distance, radius):
    """Vectorized §579. Return the multiplier of (y-c) for z-c."""
    if not np.all((ratio > 0) & np.isfinite(ratio) & (distance >= 0) & (radius >= 0)):
        raise ValueError("Check scales")
    a = 1.0 / ratio - 1
    low = np.zeros_like(ratio)
    high = (distance + radius) * np.tanh(np.abs(np.log(ratio)) / 4.0)
    plus = np.sqrt(np.maximum(0.0, a * distance + abs(a) * radius))
    minus = np.sqrt(np.maximum(0.0, -a * distance + abs(a) * radius))
    for _ in range(52):
        t = 0.5 * (low + high)
        k = np.sqrt(t / ratio)
        ok = np.maximum(0.0, plus - k) ** 2 + np.maximum(0.0, minus - k) ** 2 <= 2 * t
        high, low = np.where(ok, t, high), np.where(ok, low, t)
    k = np.sqrt(high / ratio)
    step = (np.maximum(0.0, plus - k) ** 2 - np.maximum(0.0, minus - k) ** 2) / 2
    return 1 + np.divide(step, distance, out=np.zeros_like(step), where=distance > 0)


def weights(how, ratio, distance=None, radius=None):
    if not np.all((ratio > 0) & np.isfinite(ratio)):
        raise ArithmeticError("Nonpositive mass")
    if how in ("uniform", "zero"):
        a, d = moments(ratio)
        return a, d / a
    if how in ("half", "four"):
        n = 1 if how == "half" else 4
        a = np.zeros_like(ratio)
        d = np.zeros_like(ratio)
        for i in range(n):
            s = (i + 0.5) / n
            h = ratio * (1 - s) / (ratio * (1 - s) + s)
            a += h * h / n
            d += h * (1 - s) / n
        return a, d / a
    if how == "robust":
        return np.ones_like(ratio), robust(ratio, distance, radius)
    if how == "story":
        return np.ones_like(ratio), np.ones_like(ratio)
    raise ValueError("Unknown estimator")


@dataclass(frozen=True)
class Rows:
    h: mx.array
    base: mx.array
    y: mx.array
    ratio: mx.array
    center: mx.array
    radius: mx.array


def known(bank, q, idx, w, limit):
    if bank.bias is not None or bank.packed or bank.offset != bank.length:
        raise ValueError("Use an unchanged reference prefix")
    val = f32(bank.value)
    center = val.mean(1, keepdims=True)
    radius = mx.sqrt(((val - center) ** 2).sum(-1, keepdims=True).max(axis=1, keepdims=True))
    outside = mx.concatenate([val[:, :KEEP_LEFT], val[:, -KEEP_RIGHT:]], axis=1)
    records = []
    for logits in tile(q, bank.key, limit):
        p = mx.softmax(logits, axis=-1)
        b = mx.concatenate([p[:, :, :KEEP_LEFT], p[:, :, -KEEP_RIGHT:]], axis=2)
        h = mx.take_along_axis(p, idx[:, None, :] + KEEP_LEFT, axis=2) * tr(w)
        ratio = b.sum(-1, keepdims=True) + h.sum(-1, keepdims=True)
        block = h / ratio, (b @ outside) / ratio, p @ val, ratio
        mx.eval(*block)
        records.append(block)
    data = [mx.concatenate(x, axis=1) for x in zip(*records, strict=True)]
    mx.eval(*data, center, radius)
    return Rows(*data, center, radius)


def value(data, initial, how, ridge=0.01):
    """The mass stays fixed. Only unknown values move, with a penalty toward retained entries."""
    if not 0 < ridge < float("inf"):
        raise ValueError("Check regularization")
    c = data.center if how != "zero" else mx.zeros_like(data.center)
    args = {}
    if how == "robust":
        d = mx.sqrt(((data.y - c) ** 2).sum(-1, keepdims=True))
        args = dict(distance=np.array(d, dtype=float), radius=np.array(data.radius, dtype=float))
    a, m = weights(how, np.array(data.ratio, dtype=float), **args)
    target = c + mx.array(m, dtype=mx.float32) * (data.y - c) - data.base
    h = data.h
    ht = tr(h * mx.array(a, dtype=mx.float32))
    gram = ht @ h
    reg = ridge * mx.maximum(mx.diagonal(gram, axis1=-2, axis2=-1).mean(-1), 1e-6)
    g = (gram + tr(gram)) * 0.5 + reg[:, None, None] * mx.eye(gram.shape[-1], dtype=mx.float32)
    ref = f32(initial)
    rhs = ht @ (target - h @ ref)
    correction = mx.linalg.solve(g, rhs, stream=mx.cpu)
    v = (ref + correction).astype(initial.dtype)
    mx.eval(v, reg)
    if not mx.all(mx.isfinite(v)).item():
        raise ArithmeticError("Nonfinite projection")
    return v, reg


def fit(bank, q, j, limit=128):
    options = Fit("response")
    k, v = bank.interior()
    kc, prior = take(k, j), take(v, j)
    rows = samples(q, k, v, j, options, limit)
    w = mass(rows, options)
    bias = mx.log(w[:, :, 0])
    data = known(bank, q, j, w, limit)
    result = {}
    for how in METHODS:
        u = finish(rows, w, prior, options) if how == "interior" else value(data, prior, how)[0]
        record = bank.replace(kc, u, bias)
        mx.eval(*record.arrays())
        result[how] = record
    return result


def build(model, book, count=384, size=192, limit=128):
    bank = original(model, book.prefix)
    raw, _ = prototypes(model, book.prefix, 0, count)
    q = transport(raw, bank.key.shape[0], bank.offset)
    k, _ = bank.interior()
    j = addresses("peak", k, size, rankings("peak", k, q, limit))
    return bank, fit(bank, q, j, limit)

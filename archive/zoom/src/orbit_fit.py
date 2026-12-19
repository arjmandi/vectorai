"""Write probes on a rotary trajectory and keep the compact reader's head width."""

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .folio_fit import Rows, f32, finish, mass, take, tile, tr
from .orbit_law import Family, omega


def angular(q):
    x, y = mx.split(f32(q), 2, axis=-1)
    w = mx.array(omega(q.shape[-1]), dtype=mx.float32)
    return mx.concatenate([-w * y, w * x], axis=-1)


def rotate(q, position):
    """Use double-precision arguments for the frequencies, then store the model precision."""
    p = np.asarray(position, dtype=float)[..., None] * omega(q.shape[-1])
    c, s = [mx.array(t, dtype=mx.float32) for t in (np.cos(p), np.sin(p))]
    x, y = mx.split(f32(q), 2, axis=-1)
    return mx.concatenate([c * x - s * y, s * x + c * y], axis=-1).astype(q.dtype)


def forecast(count, offset, span=128):
    """Stride 53 visits each position in a power-of-two horizon once per cycle."""
    if count < 1 or offset < 1 or span < 1 or math.gcd(53, span) != 1:
        raise ValueError("Invalid rotary forecast")
    return offset + ((np.arange(count, dtype=np.int64) * 53 + 19) % span)


def transport(raw, heads, length, old=None):
    """Raw is pre-rotary, with one query per sampled token and per query head."""
    if raw.ndim != 3 or heads < 1 or raw.shape[0] % heads:
        raise ValueError("Expected grouped-query attention")
    count = raw.shape[1]
    pos = forecast(count, length) if old is None else old
    if len(pos) != count or min(pos) < 0:
        raise ValueError("Missing or negative position")
    return rotate(raw, pos).reshape(heads, -1, raw.shape[-1])


def samples(q, k, v, j, fit, limit=128):
    """Central field and angular derivative, or a control using ordinary samples on both sides."""
    if fit.method not in ("response", "pair", "slope"):
        raise ValueError("Unknown rule for angular probes")
    if k.shape != v.shape or j.ndim != 2 or j.shape[0] != k.shape[0] or j.shape[1] == 0:
        raise ValueError("Invalid bank or selected positions")
    if fit.method == "pair":
        # No rounding back to the model's cache precision on this continuous path.
        probes = mx.concatenate([rotate(f32(q), -fit.step), rotate(f32(q), fit.step)], axis=1)
    else:
        probes = q
    values = f32(v)
    tangent = iter(tile(angular(q), k, limit)) if fit.derivative else None
    pieces = []
    for x in tile(probes, k, limit):
        w = mx.softmax(x, axis=-1)
        p = mx.take_along_axis(w, j[:, None, :], axis=2)
        y = w @ values
        if tangent is not None:
            g = next(tangent)
            d = w * (g - (g * w).sum(-1, keepdims=True))
            r = Rows(p, y, mx.take_along_axis(d, j[:, None, :], axis=2), d @ values)
        else:
            r = Rows(p, y)
        mx.eval(*r.arrays())
        pieces.append(r.arrays())
    return Rows(*(mx.concatenate(t, axis=1) for t in zip(*pieces, strict=True)))


def synthesize(q, bank, j, fit, limit=128):
    k, v = bank.interior()
    kc, vc = take(k, j), take(v, j)
    if fit.method == "raw":
        return bank.replace(kc, vc, None)
    reference = samples(q, k, v, j, fit, limit)
    w = mass(reference, fit)
    return bank.replace(kc, finish(reference, w, vc, fit), mx.log(w[:, :, 0]))


def moments(q, key, bias, step=0.0, guard=None):
    if (
        q.ndim != 3
        or key.ndim != 3
        or q.shape[::2] != key.shape[::2]
        or bias.shape != key.shape[:2]
        or min(*q.shape, *key.shape) < 1
        or not math.isfinite(step)
        or step < 0
    ):
        raise ValueError("Mismatched grouped moments")

    def add(t, col):
        return mx.concatenate([f32(t), col[:, :, None]], axis=-1)

    if guard is not None:
        if guard.ndim != 3 or key.shape[::2] != guard.shape[::2] or guard.shape[1] == 0:
            raise ValueError("Invalid proxy for the new keys")
        key = mx.concatenate([key, guard], axis=1)
        bias = mx.concatenate([bias, mx.zeros(guard.shape[:2], dtype=mx.float32)], axis=1)
    x = add(q, mx.ones(q.shape[:2], dtype=mx.float32))
    y = add(f32(key) * key.shape[-1] ** -0.5, f32(bias))
    y = y - y.mean(1, keepdims=True)
    a = tr(x) @ x
    if step:
        z = add(angular(q), mx.zeros(q.shape[:2], dtype=mx.float32))
        a = a + (step**2) * (tr(z) @ z)
    a, b = a / x.shape[1], (tr(y) @ y) / y.shape[1]
    mx.eval(a, b)
    return np.asarray(a), np.asarray(b)


@dataclass(frozen=True)
class Correction:
    u: mx.array
    v: mx.array
    left: mx.array
    right: mx.array
    fixed: bool

    @classmethod
    def from_map(cls, proj):
        return cls(
            *(
                mx.array(t, dtype=mx.float32)[:, None]
                for t in (proj.u, proj.v, proj.left, proj.right)
            ),
            bool(np.all(proj.right == 0.0)),
        )

    @property
    def size(self):
        return sum(t.nbytes for t in (self.u, self.v, self.left, self.right))

    def queries(self, q):
        if q.ndim != 3 or q.shape[0] % self.u.shape[0] or q.shape[-1] != self.u.shape[-1]:
            raise ValueError("Unknown grouping")
        x = f32(q).reshape(self.u.shape[0], -1, q.shape[-1])
        scale = (x * self.u).sum(-1, keepdims=True) * self.left - 1
        return (x + self.v * scale).astype(q.dtype).reshape(q.shape)

    def keys(self, k, beta=None):
        if k.ndim != 3 or k.shape[::2] != self.u.shape[::2]:
            raise ValueError("Unknown key group")
        if beta is None and self.fixed:
            return k
        x = f32(k)
        w = (x * self.v).sum(-1, keepdims=True) * self.right
        if beta is not None:
            if beta.shape != k.shape[:2]:
                raise ValueError("Missing mass")
            w = w - math.sqrt(k.shape[-1]) * beta[:, :, None]
        return (x + self.u * w).astype(k.dtype)


def project(q, bank, guard, method, step=0.0, ridge=0.01):
    """Use the same keys and values. The augmented column has bias zero for the guard."""
    if bank.bias is None or method not in ("fold", "query", "paired", "drop"):
        raise ValueError("Unknown folding rule or missing bias")
    if method == "drop":
        return type(bank)(bank.offset, bank.key, bank.value), None, None
    a, b = moments(q, bank.key, bank.bias, step, guard)
    f = Family.from_moments(a, b, ridge)
    if method == "paired":
        d = f.paired()[0]
    else:
        d = f.ordinary()
        if method == "query":
            d = f.compensate(d)
    update = Correction.from_map(d.project(fixed=method != "paired"))
    k = update.keys(bank.key, bank.bias)
    flat = type(bank)(bank.offset, k, bank.value)
    return flat, None if method == "fold" else update, f.cost(d)

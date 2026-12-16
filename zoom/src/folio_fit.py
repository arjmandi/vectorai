"""Write a batch of independent compact attention heads from document-only probes."""

import math
from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class Fit:
    method: str = "response"
    step: float = 0.2
    ridge: float = 0.01
    iterations: int = 48
    low: float = 1.0 / 32
    high: float = 1024.0

    def __post_init__(self):
        if self.method not in ("response", "mass", "value", "slope", "pair", "raw"):
            raise ValueError("Unknown fitting rule")
        if not (0 < self.step < 1 and self.ridge > 0 and math.isfinite(self.ridge)):
            raise ValueError("Invalid scale or penalty")
        if (
            not isinstance(self.iterations, int)
            or self.iterations < 1
            or not (0 < self.low < 1 < self.high and math.isfinite(self.high))
        ):
            raise ValueError("Invalid mass solver")

    @property
    def derivative(self):
        return self.method in ("mass", "value", "slope")


@dataclass(frozen=True)
class Rows:
    p: mx.array
    y: mx.array
    dp: mx.array | None = None
    dy: mx.array | None = None

    def arrays(self):
        return [v for v in (self.p, self.y, self.dp, self.dy) if v is not None]


def take(v, j):
    """Gather a different subset of sequence positions per head."""
    if v.ndim != 3 or j.ndim != 2 or v.shape[0] != j.shape[0]:
        raise ValueError("Mismatched heads")
    return mx.take_along_axis(v, j[:, :, None], axis=1)


def tr(x):
    return mx.swapaxes(x, -2, -1)


def f32(x):
    return x.astype(mx.float32)


def tile(q, k, limit):
    if (
        q.ndim != 3
        or k.ndim != 3
        or q.shape[0] != k.shape[0]
        or q.shape[2] != k.shape[2]
        or min(*q.shape, *k.shape, limit) <= 0
    ):
        raise ValueError("Mismatched probe or key dimensions")
    kt = tr(f32(k))
    unit = k.shape[-1] ** -0.5
    for start in range(0, q.shape[1], limit):
        yield (f32(q[:, start : start + limit]) * unit) @ kt


def rankings(rule, k, q=None, limit=128):
    """Return all interior addresses in descending order of priority."""
    if k.ndim != 3 or min(k.shape) <= 0:
        raise ValueError("Invalid keys")
    if rule == "keydiff":
        u = f32(k)
        u = u * mx.rsqrt(mx.maximum((u * u).sum(-1, keepdims=True), 1.0e-24))
        importance = -(u * u.mean(1, keepdims=True)).sum(-1)
    elif rule == "peak" and q is not None:
        importance = mx.zeros(k.shape[:2], dtype=mx.float32)
        for scores in tile(q, k, limit):
            importance = mx.maximum(importance, mx.softmax(scores, axis=-1).max(1))
            mx.eval(importance)
    else:
        raise ValueError("Missing or unknown key selection")
    return mx.argsort(-importance, axis=1)


def addresses(rule, k, size, order=None):
    if k.ndim != 3 or not 1 <= size <= k.shape[1]:
        raise ValueError("Invalid number of keys")
    heads, n = k.shape[:2]
    if rule in ("keydiff", "peak"):
        if order is None or order.shape != (heads, n):
            raise ValueError("Missing rankings")
        return mx.sort(order[:, :size], axis=1)
    if rule == "trail":
        idx = mx.arange(n - size, n, dtype=mx.int32)
    elif rule == "stride":
        idx = ((2 * mx.arange(size, dtype=mx.int32) + 1) * n) // (2 * size)
    else:
        raise ValueError("Unknown mask")
    return mx.broadcast_to(idx, (heads, size))


def samples(q, k, v, j, fit, limit=128):
    """Per query, form selected columns only and the full response. Release each large tile."""
    if k.shape != v.shape or j.ndim != 2 or j.shape[0] != k.shape[0] or j.shape[1] == 0:
        raise ValueError("Inconsistent original bank or selection")
    pieces = []
    val = f32(v)
    for x in tile(q, k, limit):
        scales = (1.0 - fit.step, 1.0 + fit.step) if fit.method == "pair" else (1.0,)
        for t in scales:
            w = mx.softmax(t * x, axis=-1)
            p = mx.take_along_axis(w, j[:, None, :], axis=2)
            y = w @ val
            if fit.derivative:
                d = w * (x - (w * x).sum(-1, keepdims=True))
                a = Rows(p, y, mx.take_along_axis(d, j[:, None, :], axis=2), d @ val)
            else:
                a = Rows(p, y)
            mx.eval(*a.arrays())
            pieces.append(a.arrays())
    return Rows(*(mx.concatenate(t, axis=1) for t in zip(*pieces, strict=True)))


def projected(gram, target, fit):
    """Diagonal rescaling, a Gershgorin step bound and projection in the rescaled box."""
    scale = mx.sqrt(mx.maximum(mx.diagonal(gram, axis1=-2, axis2=-1), 1.0e-12))[:, :, None]
    g = gram / (scale * tr(scale))
    t = target / scale
    lip = mx.maximum(mx.abs(g).sum(-1).max(-1, keepdims=True)[:, :, None], 1.0e-8)
    # Fit corrections around the physical values, so the exact full-bank solution
    # has a zero residual even near a nearly singular Gram matrix.
    lo = scale * (fit.low - 1.0)
    hi = scale * (fit.high - 1.0)
    z = u = mx.zeros_like(scale)
    n = 1.0
    for _ in range(fit.iterations):
        nxt = mx.minimum(mx.maximum(z + (t - g @ z) / lip, lo), hi)
        new = (1.0 + math.sqrt(1.0 + 4.0 * n * n)) / 2.0
        z = nxt + ((n - 1.0) / new) * (nxt - u)
        u = nxt
        n = new
    return mx.clip(1.0 + u / scale, fit.low, fit.high)


def mass(rows, fit):
    p = rows.p
    gram = tr(p) @ p
    target = tr(p) @ (1.0 - p.sum(-1, keepdims=True))
    if fit.method in ("mass", "slope"):
        dp = rows.dp * fit.step
        gram = gram + tr(dp) @ dp
        target = target - tr(dp) @ dp.sum(-1, keepdims=True)
    return projected(gram, target, fit)


def solve(rows, w, original, fit):
    if w.shape != original.shape[:2] + (1,) or w.shape[:2] != (rows.p.shape[0], rows.p.shape[2]):
        raise ValueError("Inconsistent coefficient dimensions")
    p = rows.p * tr(w)
    r = mx.maximum(p.sum(-1, keepdims=True), 1.0e-30)
    h = p / r
    d = f32(original)
    gram = tr(h) @ h
    rhs = tr(h) @ (rows.y - h @ d)
    if fit.method in ("value", "slope"):
        dp = rows.dp * tr(w)
        a = (dp - h * dp.sum(-1, keepdims=True)) / r
        gram = gram + (fit.step**2) * (tr(a) @ a)
        rhs = rhs + (fit.step**2) * (tr(a) @ (rows.dy - a @ d))
    reg = fit.ridge * mx.maximum(mx.diagonal(gram, axis1=-2, axis2=-1).mean(-1), 1.0e-6)
    eye = mx.eye(gram.shape[-1], dtype=gram.dtype)
    g = 0.5 * (gram + tr(gram)) + reg[:, None, None] * eye
    correction = mx.linalg.solve(g, rhs, stream=mx.cpu)
    return d + correction, reg


def finish(rows, w, original, fit):
    if fit.method == "raw":
        return original
    return solve(rows, w, original, fit)[0].astype(original.dtype)


def synthesize(q, k, v, j, fit, limit=128):
    """The compact K,V keep their storage type. Log multiplicities are stored in float32."""
    kc = take(k, j)
    vc = take(v, j)
    if fit.method == "raw":
        return kc, vc, None
    rows = samples(q, k, v, j, fit, limit)
    w = mass(rows, fit)
    return kc, finish(rows, w, vc, fit), mx.log(w[:, :, 0])

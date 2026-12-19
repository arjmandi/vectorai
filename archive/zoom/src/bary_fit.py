"""Batched single-precision constrained moment fits for ragged attention heads."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_fit import f32, take, tr
from .match_fit import observe, store_head


@dataclass(frozen=True)
class Rule:
    power: int = 1
    steps: int = 1
    derivative: bool = False

    def __post_init__(self):
        if (
            self.power not in (0, 1, 2)
            or not isinstance(self.steps, int)
            or self.steps < 1
            or not isinstance(self.derivative, bool)
        ):
            raise ValueError("Invalid weight or step count")


def project(y):
    """Rowwise Euclidean projection using the message RMS metric."""
    d = y.shape[-1] - 1
    if y.ndim != 3 or d < 1:
        raise ValueError("Missing message coordinate")
    s, z = y[:, :, :1], y[:, :, 1:]
    desc = -mx.sort(-mx.abs(z), axis=-1)
    values = (d * s + mx.cumsum(desc, axis=-1)) / mx.arange(d + 1, 2 * d + 1, dtype=y.dtype)
    a = mx.maximum(0.0, mx.maximum(s, values.max(axis=-1, keepdims=True)))
    return mx.concatenate([a, mx.clip(z, -a, a)], axis=-1)


def triangle(y):
    """Round back into the cone after an analytically feasible first step."""
    a = mx.maximum(y[:, :, :1], 0.0)
    return mx.concatenate([a, mx.clip(y[:, :, 1:], -a, a)], axis=-1)


def fit(rows, original, full, lengths, rule):
    """Inputs include the padded original subset, full source values and true head widths.

    The anchor's message and response are in the same original coordinates. Its
    mass is one. Unobserved and extra columns receive no correction. No matrix
    of size retained-by-omitted is constructed.
    """
    p = rows.p
    if p.ndim != 3 or min(p.shape) < 1 or full.ndim != 3:
        raise ValueError("Missing columns")
    h, b, m = p.shape
    d = full.shape[-1]
    if (
        original.shape != (h, m, d)
        or full.shape[0] != h
        or m > full.shape[1]
        or rows.y.shape != (h, b, d)
        or len(lengths) != h
        or min(lengths) < 1
        or max(lengths) > m
        or not isinstance(rule, Rule)
        or (
            rule.derivative
            and (
                rows.dp is None
                or rows.dp.shape != p.shape
                or rows.dy is None
                or rows.dy.shape != rows.y.shape
            )
        )
    ):
        raise ValueError("Incompatible fit arrays")
    lo = f32(full.min(axis=1, keepdims=True))
    hi = f32(full.max(axis=1, keepdims=True))
    center = (hi + lo) * 0.5
    scale = mx.where(hi > lo, (hi - lo) * 0.5, 1.0)
    u = (f32(original) - center) / scale
    x0 = mx.concatenate([mx.ones_like(u[:, :, :1]), u], axis=-1)
    live = mx.arange(m)[None, None, :] < mx.array(list(lengths))[:, None, None]
    a = mx.where(live, f32(p), 0.0)
    rho = a.sum(axis=-1, keepdims=True)
    message = mx.where(hi > lo, (f32(rows.y) - center) / scale, 0.0)
    target = mx.concatenate([mx.ones_like(rho), message], axis=-1)
    w = mx.maximum(rho, 2.0**-20) ** (-rule.power) if rule.power else mx.ones_like(rho)
    if rule.derivative:
        slope = mx.where(live, f32(rows.dp) * 0.5, 0.0)
        dy = mx.where(hi > lo, f32(rows.dy) / scale, 0.0)
        db = mx.concatenate([mx.zeros_like(rho), 0.5 * dy], axis=-1)
        a = mx.concatenate([a, slope], axis=1)
        target = mx.concatenate([target, db], axis=1)
        w = mx.concatenate([w, w], axis=1)
        magnitude = mx.abs(a)
        diagonal = tr(magnitude) @ (w * magnitude.sum(axis=-1, keepdims=True))
    else:
        diagonal = tr(a) @ (w * rho)
    rhs = tr(a) @ (w * (target - a @ x0))
    # Drop a column only when its metric is too small to invert safely in float32.
    inv = mx.where(diagonal >= 2.0**-96, 1.0 / mx.maximum(diagonal, 2.0**-96), 0.0)
    step = rhs * inv
    delta = project(step) if rule.derivative else triangle(step)
    if rule.steps > 1:
        gram = tr(a) @ (w * a)
        for _ in range(1, rule.steps):
            delta = project(delta + (rhs - gram @ delta) * inv)
    x = x0 + delta
    mass = x[:, :, :1]
    value = mx.clip(center + scale * (x[:, :, 1:] / mass), lo, hi)
    return mass, value


def heads(bank, q, order, budget, rule, limit=128):
    """Fit once per layer. Return only physical entries in their ranked order."""
    k, v = bank.interior()
    size = max(budget)
    if (
        len(budget) != k.shape[0]
        or min(budget) < 1
        or size > order.shape[1]
        or not isinstance(rule, Rule)
    ):
        raise ValueError("Invalid selection")
    j = order[:, :size]
    keys, values = take(k, j), take(v, j)
    _, rows = observe(q, k, v, j, rule.derivative, limit)
    weights, messages = fit(rows, values, v, budget, rule)
    logbias = mx.log(weights[:, :, 0])
    result = messages.astype(v.dtype)
    banks = [
        store_head(bank, h, keys[h, :n], result[h, :n], logbias[h, :n])
        for h, n in enumerate(budget)
    ]
    mx.eval([(b.key, b.value, b.weight) for b in banks])
    return banks

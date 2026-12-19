"""Accelerated implementation of the complete particle system. No external states."""

import mlx.core as mx
import numpy as np
from particles import MODES, read
from record import STEPS, grid


def pad64(t):
    if t.shape[-1] > 64:
        raise ValueError("This kernel supports width at most 64")
    if t.shape[-1] < 64:
        return mx.pad(t, [(0, 0), (0, 64 - t.shape[-1])])
    return t


def logits(q, k, correction):
    out = (q @ k.T) * (q.shape[-1] ** -0.5)
    if correction:
        out = out + mx.eye(q.shape[0]) * correction
    return out


def attend(q, k, v, fused, correction=0.0):
    if fused:
        if correction:
            raise ValueError("Subsample correction applies only at training time")
        out = mx.fast.scaled_dot_product_attention(
            pad64(q)[None, None],
            pad64(k)[None, None],
            pad64(v)[None, None],
            scale=q.shape[-1] ** -0.5,
            force_fused=True,
        )
        return out[0, 0, :, : v.shape[-1]]
    return mx.softmax(logits(q, k, correction), axis=-1) @ v


def forward(spec, par, x, *, mode="full", fused=False, observe=None, subset=False):
    """Evolve all components using the shared scalar factor of the position channels."""
    a, p = spec.a, spec.p
    correction = float(np.log((len(x) - 1) / (spec.n - 1))) if subset else 0.0
    q0, k0, v0 = (x @ par[k][:, -p:].T for k in ("q", "k", "v"))
    if spec.kind == "direct":
        return attend(q0, k0, v0, fused, correction)
    gain = spec.kind == "evolving" and mode not in ("fixed", "schedule")
    fixed = spec.kind == "frozen" or mode == "fixed"
    if fixed:
        q, k = q0, k0
        if not fused:
            constant = mx.softmax(logits(q, k, correction), axis=-1)

    def field(c, r):
        if fixed:
            query, key = q, k
        else:
            query, key = q0 * r, k0 * r
            if gain:
                query = query + c @ par["q"][:, :a].T
                key = key + c @ par["k"][:, :a].T
        values = r * v0 + c @ par["v"][:, :a].T
        if observe:
            observe(query, key, c, values)
        if mode == "identity":
            output = values
        elif mode == "uniform":
            output = mx.mean(values, axis=0, keepdims=True)
        elif fixed and not fused:
            output = constant @ values
        else:
            output = attend(query, key, values, fused, correction)
        return output - c

    c, r = mx.zeros_like(v0), 1.0
    ds = 1 / STEPS
    for _ in range(STEPS):
        u, ru = field(c, r), -r
        v, rv = field(c + ds / 2 * u, r + ds / 2 * ru), -(r + ds / 2 * ru)
        w, rw = field(c + ds / 2 * v, r + ds / 2 * rv), -(r + ds / 2 * rv)
        z, rz = field(c + ds * w, r + ds * rw), -(r + ds * rw)
        c = c + ds / 6 * (u + 2 * v + 2 * w + z)
        r += ds / 6 * (ru + 2 * rv + 2 * rw + rz)
    return c


def tensors(weights):
    return {k: mx.array(t, mx.float32) for k, t in weights.items()}


def solve(wire, q=None, *, mode="full", fused=True):
    if q is not None or mode not in MODES:
        raise ValueError("No external embeddings")
    s, par = read(wire)
    x = grid(s.n, s.p)[0]
    if mode == "permuted":
        x = x[np.random.default_rng(46129).permutation(s.n)]
    z = forward(s, tensors(par), mx.array(x, mx.float32), mode=mode, fused=fused)
    return np.array(z, dtype=float)[None]

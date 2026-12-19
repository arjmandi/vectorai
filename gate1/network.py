"""Differentiable writer. MLX is used only for the inverse optimization."""

import time

import mlx.core as mx
import numpy as np
from budget import encode_network, ridge
from record import STEPS, restore


def initialize(s, panel, seed):
    rng = np.random.default_rng(seed)
    g, p, m, d = s.groups, s.p, s.m, s.d
    if s.kind == "kv":
        from attention import refit

        k = rng.normal(size=(g, m, p)) * 0.65
        mass = np.zeros((g, m))
        params = {"b": k, "a": refit(panel, k, mass, 0.01), "bias": mass}
        return {key: mx.array(t, mx.float32) for key, t in params.items()}
    b = rng.normal(size=(g, m, p)) / np.sqrt(p)
    bias = rng.normal(size=(g, m)) * 0.3
    a = rng.normal(size=(g, m if s.kind == "flow" else d, m)) * (0.32 / np.sqrt(m))
    out = np.zeros((g, d))
    for j in range(g):
        x = panel.x[:, j] if g > 1 else panel.x[0]
        y = panel.y[:, j] if g > 1 else panel.y[0]
        if s.kind == "flow":
            w, c = ridge(x, y)
            gain = 0.7 / (1.0 - np.exp(-0.7))
            b[j, :d], bias[j, :d] = gain * w, gain * c
        else:
            if s.kind == "sine":
                b[j] *= 2.5 if g == 1 else 0.8
            h = x @ b[j].T + bias[j]
            h = np.tanh(h) if s.kind == "tanh" else np.sin(h)
            a[j], out[j] = ridge(h, y)
    params = {"b": b, "a": a, "bias": bias}
    if s.kind != "flow":
        params["out"] = out
    return {k: mx.array(v, mx.float32) for k, v in params.items()}


def qat(params, s):
    """Straight-through gradients for the same wire format as the portable reader."""
    k = (1 << (s.bits - 1)) - 1

    def fake(name, x):
        if name in ("bias", "out"):
            v = x.astype(mx.float16).astype(mx.float32)
        else:
            scale = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True) / k, 2.0**-24)
            scale = scale.astype(mx.float16).astype(mx.float32)
            v = mx.clip(mx.round(x / scale), -k, k) * scale
        return x + mx.stop_gradient(v - x)

    return {name: fake(name, x) for name, x in params.items()}


def forward(w, x, s):
    """Batch-major on entry, group-major inside. Matches record.restore."""

    def linear(z, matrix):
        return z @ matrix.transpose(0, 2, 1)

    def back(z):
        return z if s.groups == 1 else z.transpose(1, 0, 2)

    if s.kind == "kv":
        scores = linear(back(x), w["b"]) / float(np.sqrt(s.p)) + w["bias"][:, None, :]
        return back(mx.softmax(scores, axis=-1) @ w["a"])
    drive = linear(back(x), w["b"]) + w["bias"][:, None, :]
    if s.kind != "flow":
        h = mx.tanh(drive) if s.kind == "tanh" else mx.sin(drive)
        return back(linear(h, w["a"]) + w["out"][:, None, :])

    def field(h):
        axis = 1 if s.groups == 1 else 0
        left, right = mx.roll(h, 1, axis), mx.roll(h, -1, axis)
        g = h + 0.25 * left - 0.125 * right
        local = 0.17 * (mx.roll(h, 1, 2) - mx.roll(h, -1, 2))
        return drive - 0.7 * h + local + 0.09 * (left - right) + linear(mx.tanh(g), w["a"])

    h = mx.zeros_like(drive)
    ds = 1.0 / STEPS
    for _ in range(STEPS):
        k1 = field(h)
        k2 = field(h + 0.5 * ds * k1)
        k3 = field(h + 0.5 * ds * k2)
        k4 = field(h + ds * k3)
        h = h + (ds / 6) * (k1 + 2 * (k2 + k3) + k4)
    return back(h[..., : s.d])


def optimizer(s, quantized):
    def objective(weights, x, y):
        params = qat(weights, s) if quantized else weights
        yhat = forward(params, x, s)
        return mx.mean(mx.square(yhat - y))

    grad = mx.value_and_grad(objective)

    @mx.compile
    def step(state, x, y, lr):
        params, m, v = state
        loss, gradients = grad(params, x, y)
        m1, v1, proposed = {}, {}, {}
        for k, w in params.items():
            m1[k] = m[k] * 0.9 + 0.1 * gradients[k]
            v1[k] = v[k] * 0.999 + 0.001 * mx.square(gradients[k])
            proposed[k] = w - lr * m1[k] / (mx.sqrt(v1[k]) + 1e-10)
        return (proposed, m1, v1), loss

    return step


def python_params(params):
    return {k: np.array(v, dtype=np.float64) for k, v in params.items()}


def initial_adam(params):
    zeros = {k: mx.zeros_like(v) for k, v in params.items()}
    return params, zeros, zeros


def evaluate_record(model, spec, panel, cap):
    wire = encode_network(spec, python_params(model), cap)
    pred = restore(wire, panel.xv if spec.groups > 1 else None)
    if not np.all(np.isfinite(pred)):
        raise ValueError("Non-finite endpoint")
    rrse = float(np.sqrt(np.sum((pred - panel.yv) ** 2) / np.sum(panel.yv**2)))
    return rrse, wire


def clip_feedback(state):
    """Spectral projection on the full-precision writer every 20 updates."""
    params, first, second = state
    u, singular, vt = np.linalg.svd(np.array(params["a"], dtype=np.float64), full_matrices=False)
    clipped = (u * np.minimum(4.5, singular)[:, None, :]) @ vt
    return {**params, "a": mx.array(clipped, mx.float32)}, first, second


def train(panel, s, cap, *, iterations, step_size, batch=128, seed=7539, verbose=False):
    """Select quantized checkpoints on the writer-side states, never on answer labels."""
    begin = time.perf_counter()
    x, y = (mx.array(t, mx.float32) for t in (panel.x, panel.y))
    gen = np.random.default_rng(seed + 11)
    state = initial_adam(initialize(s, panel, seed))
    mx.eval(state, x, y)
    best = (np.inf, None)
    metrics = []
    step = optimizer(s, False)
    start_qat = (iterations * 2) // 3
    for i in range(iterations + 1):
        if s.kind == "flow" and i and i % 20 == 0:
            state = clip_feedback(state)
        if i % max(1, iterations // 10) == 0 or i in (start_qat, iterations):
            rrse, wire = evaluate_record(state[0], s, panel, cap)
            if rrse < best[0]:
                best = (rrse, wire)
            row = {"step": i, "elapsed": time.perf_counter() - begin, "writer_rrse": rrse}
            metrics.append(row)
            if verbose:
                print(i, f"{row['elapsed']:.2f}", f"{rrse:.6f}", flush=True)
        if i == iterations:
            break
        if i == start_qat:
            step = optimizer(s, True)
            state = initial_adam(state[0])
        if i < start_qat:
            t, total, peak = i + 1, start_qat, step_size
        else:
            t, total, peak = i - start_qat + 1, iterations - start_qat, step_size * 0.2
        lr = peak * (0.55 + 0.45 * np.cos(np.pi * t / total))
        lr *= np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        if s.groups > 1:
            ids = mx.array(gen.integers(len(panel.x), size=batch, dtype=np.int32))
            bx, by = x[ids], y[ids]
        else:
            bx, by = x, y
        state, loss = step(state, bx, by, mx.array(lr, dtype=mx.float32))
        mx.eval(state, loss)
    return best[1], metrics

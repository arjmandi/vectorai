"""Training loop for per-collection nonlocal inverse problems. Input is a state array only."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from budget import ridge
from network import initial_adam, python_params
from optimize import adam
from particles import encode, read
from particles_mlx import forward, tensors
from record import grid
from static import rrse

SEED = 68154


def initialize(s, x, y, seed, amplitude):
    rng = np.random.default_rng(seed)
    par = {}
    for k, (rows, cols) in s.shapes.items():
        w = rng.normal(size=(rows, cols))
        w[:, -s.p :] *= (2 / s.p) ** 0.5
        w[:, : -s.p] *= (1 / s.a) ** 0.5
        if k == "v":
            w *= 0.25
            gain = 1.0 if s.kind == "direct" else 3.0
            w[:, -s.p :] += gain * ridge(x, y, 0.01)[0]
        else:
            w *= amplitude
        par[k] = w
    par["k"] = 0.7 * par["q"] + np.sqrt(0.51) * par["k"]
    return tensors(par)


def qat(params, bits):
    high = (1 << (bits - 1)) - 1
    out = {}
    for key, t in params.items():
        scale = mx.maximum(mx.max(mx.abs(t), axis=-1, keepdims=True) / high, 2.0**-24)
        scale = scale.astype(mx.float16).astype(mx.float32)
        v = mx.clip(mx.round(t / scale), -high, high) * scale
        out[key] = t + mx.stop_gradient(v - t)
    return out


def objective(s, rounding, correction):
    def loss(params, x, y):
        w = qat(params, s.bits) if rounding else params
        return mx.mean(mx.square(forward(s, w, x, subset=correction) - y))

    return loss


def train(
    y,
    s,
    cap,
    *,
    iterations,
    batch,
    amplitude=1.0,
    rate=0.006,
    seed=SEED,
    verbose=False,
    checks=6,
    correction=False,
):
    start = perf_counter()
    if y.shape != (s.n, s.a):
        raise ValueError("Incompatible targets")
    pos = grid(s.n, s.p)[0]
    state = initial_adam(initialize(s, pos, y, seed, amplitude))
    x0 = mx.array(pos, mx.float32)
    y0 = mx.array(y, mx.float32)
    mx.eval(state, x0, y0)
    rng = np.random.default_rng(seed + 11)
    opt = adam(objective(s, False, correction))
    boundary = iterations * 2 // 3
    best = float("inf"), None
    trace = []
    split = set(np.linspace(0, iterations, num=checks + 1, dtype=int))
    split.add(boundary)
    for i in range(iterations + 1):
        if i in split:
            data = encode(s, python_params(state[0]), cap)
            q = tensors(read(data)[1])
            z = np.array(forward(s, q, x0, fused=True), dtype=float)
            score = rrse(y, z)
            if not np.isfinite(score):
                raise ArithmeticError("Invalid attention state")
            if score < best[0]:
                best = score, data
            trace.append({"step": i, "rrse": score, "seconds": perf_counter() - start})
            if verbose:
                print(i, round(score, 6), round(trace[-1]["seconds"], 1), flush=True)
        if i == iterations:
            break
        if i == boundary:
            opt = adam(objective(s, True, correction))
            state = initial_adam(state[0])
        if i < boundary:
            t, total, peak = i + 1, boundary, rate
        else:
            t, total, peak = i - boundary + 1, iterations - boundary, rate * 0.20
        lr = peak * (0.55 + 0.45 * np.cos(np.pi * t / total)) * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        if 0 < batch < s.n:
            idx = mx.array(rng.choice(s.n, batch, replace=False), mx.int32)
            x, y_batch = x0[idx], y0[idx]
        else:
            x, y_batch = x0, y0
        state, value = opt(state, x, y_batch, mx.array(lr, mx.float32))
        mx.eval(state, value)
        if i % 100 == 99 and not np.isfinite(float(value)):
            raise ArithmeticError("Non-finite objective")
    return best, trace

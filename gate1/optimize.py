"""Common exploratory writer loop. Main study uses the earlier locked network.py."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from network import initial_adam


def adam(objective, *, epsilon=1e-10):
    gradients = mx.value_and_grad(objective)

    @mx.compile
    def step(state, x, y, lr):
        params, m, v = state
        loss, grads = gradients(params, x, y)
        m1, v1, updated = {}, {}, {}
        for key, w in params.items():
            m1[key] = m[key] * 0.9 + 0.1 * grads[key]
            v1[key] = v[key] * 0.999 + 0.001 * mx.square(grads[key])
            updated[key] = w - lr * m1[key] / (mx.sqrt(v1[key]) + epsilon)
        return (updated, m1, v1), loss

    return step


def optimize(
    x,
    y,
    params,
    objective,
    measure,
    *,
    seed,
    iterations,
    rate,
    batch,
    projection=None,
    verbose=False,
    epsilon=1e-10,
):
    """Objective(quantized) produces a function of (params, batch x, batch y)."""
    start = perf_counter()
    x, y = mx.array(x, mx.float32), mx.array(y, mx.float32)
    state = initial_adam(params)
    rng = np.random.default_rng(seed + 11)
    mx.eval(state, x, y)
    best = (np.inf, None)
    log = []
    boundary = iterations * 2 // 3
    step = adam(objective(False), epsilon=epsilon)
    for i in range(iterations + 1):
        if projection and i and i % 20 == 0:
            state = projection(state)
        if i % max(1, iterations // 10) == 0 or i in (boundary, iterations):
            value, wire = measure(state[0])
            if not np.isfinite(value):
                raise ArithmeticError("Non-finite writer error")
            if value < best[0]:
                best = value, wire
            entry = {"step": i, "elapsed": perf_counter() - start, "writer_rrse": float(value)}
            log.append(entry)
            if verbose:
                print(entry, flush=True)
        if i == iterations:
            break
        if i == boundary:
            step = adam(objective(True), epsilon=epsilon)
            state = initial_adam(state[0])
        if i < boundary:
            t, total, peak = i + 1, boundary, rate
        else:
            t, total, peak = i - boundary + 1, iterations - boundary, rate * 0.2
        lr = peak * (0.55 + 0.45 * np.cos(np.pi * t / total)) * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        if batch:
            ids = mx.array(rng.integers(len(x), size=batch, dtype=np.int32))
            bx, by = x[ids], y[ids]
        else:
            bx, by = x, y
        state, loss = step(state, bx, by, mx.array(lr, dtype=mx.float32))
        mx.eval(state, loss)
    return best, log

"""Fit independent-site and dense-interaction controls under the frozen recipe."""

import argparse

import mlx.core as mx
import numpy as np
from budget import cap_for, encode_network, largest, novel, semantic
from common import BOOKS, TASKS, digest, save_json
from coupled import TAG, solve, unwrap, wrap
from fit import BATCH, ITERATIONS, RATES, SEED, complete, log_path, record_path
from network import clip_feedback, initialize, python_params, qat
from optimize import optimize
from record import STEPS, Payload
from static import rrse


def mix_mx(h, axis):
    n = h.shape[axis]
    m = 1 << (n - 1).bit_length()
    x = h.swapaxes(axis, 2)
    if n < m:
        x = mx.pad(x, [(0, 0), (0, 0), (0, m - n)])
    z = x.reshape(*x.shape[:2], m // 2, 2).swapaxes(2, 3)
    z = mx.hadamard_transform(z, scale=float(m**-0.5))
    v = mx.stack([z[:, :, 1], -z[:, :, 0]], axis=-1).reshape(x.shape)
    return v[:, :, :n].swapaxes(axis, 2)


def forward(weights, x, s, mode):
    axis = 1 if s.groups == 1 else 0
    inp = x if axis else x.transpose(1, 0, 2)
    drive = inp @ weights["b"].transpose(0, 2, 1) + weights["bias"][:, None, :]
    a = weights["a"].transpose(0, 2, 1)

    def f(h):
        local = 0.17 * (mx.roll(h, 1, 2) - mx.roll(h, -1, 2))
        z = drive - 0.7 * h + local
        if mode == "global":
            u = mix_mx(h, axis)
            z = z + 0.18 * u
            h = h + 0.375 * u
        return z + mx.tanh(h) @ a

    h = mx.zeros_like(drive)
    ds = 1 / STEPS
    for _ in range(STEPS):
        k1 = f(h)
        k2 = f(h + 0.5 * ds * k1)
        k3 = f(h + 0.5 * ds * k2)
        k4 = f(h + ds * k3)
        h = h + (ds / 6) * (k1 + 2 * (k2 + k3) + k4)
    h = h[..., : s.d]
    return h if axis else h.transpose(1, 0, 2)


def fit_one(panel, cap, mode, bits, iterations=ITERATIONS, verbose=False):
    s = largest(panel, "flow", bits, cap)
    if not s:
        return None
    seed = SEED
    lr = RATES[panel.name.split("-")[0]]["flow"]

    def objective(quantized):
        def fn(params, x, y):
            w = qat(params, s) if quantized else params
            return mx.mean(mx.square(forward(w, x, s, mode) - y))

        return fn

    def measure(params):
        wire = wrap(encode_network(s, python_params(params), cap), mode)
        pred = solve(wire, panel.xv if panel.groups > 1 else None)
        return rrse(panel.yv, pred), wire

    best, log = optimize(
        panel.x,
        panel.y,
        initialize(s, panel, seed),
        objective,
        measure,
        seed=seed,
        iterations=iterations,
        rate=lr,
        batch=BATCH if panel.groups > 1 else 0,
        projection=clip_feedback,
        verbose=verbose,
    )
    return best, {"bits": bits, "width": s.m, "selection_error": best[0], "log": log}


def fit_graph(panel, cap, mode):
    if complete(panel.name, cap, mode):
        return
    winner, trials = (np.inf, None), []
    for bits in (8, 4):
        print("fit", panel.name, cap, mode, bits, flush=True)
        result = fit_one(panel, cap, mode, bits)
        if result is None:
            continue
        best, history = result
        if best[0] < winner[0]:
            winner = best
        trials.append(history)
        mx.clear_cache()
    path = record_path(panel.name, cap, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = winner[1]
    assert len(data) == cap
    kind, original = unwrap(data)
    assert kind == mode
    r = Payload(original)
    path.write_bytes(data)
    save_json(
        log_path(panel.name, cap, mode),
        {
            "panel": panel.name,
            "cap": cap,
            "method": mode,
            "used": r.used,
            "sha256": digest(path),
            "schema": r.spec.__dict__,
            "writer_rrse": winner[0],
            "trials": trials,
            "iterations": ITERATIONS,
            "seed": SEED,
        },
    )
    print("saved", panel.name, mode, r.used, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=int, choices=BOOKS, nargs="*", default=BOOKS)
    p.add_argument("--tasks", type=int, choices=TASKS, nargs="*", default=TASKS)
    p.add_argument("--modes", nargs="+", choices=tuple(TAG), default=tuple(TAG))
    a = p.parse_args()
    for graph in a.modes:
        for b in a.books:
            fit_graph(novel(b), 32768, graph)
        for t in a.tasks:
            fit_graph(semantic(t, "test"), cap_for(t, 2), graph)

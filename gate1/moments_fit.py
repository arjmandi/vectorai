"""Inverse fitting of an attention response model using projected book moments."""

import argparse

import mlx.core as mx
import numpy as np
from attention import kv_spec
from budget import novel
from common import BOOKS, digest, save_json
from fit import complete, log_path, publish, record_path
from moments import CAP, HEADS, KINDS, D, encode, read, solve, used, width
from network import python_params, train
from novels import original
from optimize import optimize
from record import STEPS
from static import rrse

SEED = 77291
STEPS_FIT = 3600


def statistics(book, panel):
    center = panel.x.mean(axis=0).astype("<f2").astype(np.float64)
    keys, values = original(book)
    means, slopes = [], []
    for j in range(HEADS):
        k, v = keys[:, j].astype(np.float64), values[:, j].astype(np.float64)
        a = k @ center[j] / np.sqrt(D)
        p = np.exp(a - a.max())
        p /= p.sum()
        mu = p @ v
        w = ((v - mu) * p[:, None]).T @ k / np.sqrt(D)
        means.append(mu)
        slopes.append(w * 8)
    return center, np.stack(means), np.stack(slopes)


def init(stats, r, seed=SEED):
    _, mean, w = stats
    rng = np.random.default_rng(seed)
    par = {
        "w": w,
        "mu": mean,
        "b": rng.normal(size=(HEADS, r)) * 0.08,
        "d": rng.normal(size=(HEADS, r, D)) * 0.65 / np.sqrt(D),
        "c": rng.normal(size=(HEADS, r, D)) * 0.18 / np.sqrt(r),
    }
    return {k: mx.array(t, mx.float32) for k, t in par.items()}


def rounded_par(params, bits):
    high = (1 << (bits - 1)) - 1
    out = {}
    for key, t in params.items():
        if key in ("mu", "b"):
            v = t.astype(mx.float16).astype(mx.float32)
        else:
            scale = mx.maximum(mx.max(mx.abs(t), axis=-1, keepdims=True) / high, 2.0**-24)
            scale = scale.astype(mx.float16).astype(mx.float32)
            v = mx.clip(mx.round(t / scale), -high, high) * scale
        out[key] = t + mx.stop_gradient(v - t)
    return out


def forward(params, x, kind):
    x = x.transpose(1, 0, 2)
    affine = x @ params["w"].transpose(0, 2, 1)
    w = x @ params["d"].transpose(0, 2, 1)
    b = params["b"][:, None, :]
    c = params["c"]
    if kind != "closure":
        slope = 0.5 if kind == "half_curve" else 1.0
        h = affine + (w * mx.tanh(slope * w + b)) @ c
        return params["mu"] + 0.125 * h.transpose(1, 0, 2)
    beta = mx.tanh(b)

    def shift(y, axis=2):
        return mx.roll(y, 1, axis) - mx.roll(y, -1, axis)

    def field(h, z):
        phase = mx.tanh(z)
        a = affine + (w * phase) @ c + 0.12 * shift(h) + 0.01 * shift(h, 0)
        g = w * (1 + beta * phase) - 0.5 * z + 0.13 * shift(z) + 0.25 * (h @ c.transpose(0, 2, 1))
        return a, g

    h, z = mx.zeros_like(affine), mx.zeros_like(w)
    ds = 1 / STEPS
    for _ in range(STEPS):
        a, b1 = field(h, z)
        e, b2 = field(h + a * (ds / 2), z + b1 * (ds / 2))
        g, b3 = field(h + e * (ds / 2), z + b2 * (ds / 2))
        k, b4 = field(h + g * ds, z + b3 * ds)
        h = h + ds / 6 * (a + 2 * (e + g) + k)
        z = z + ds / 6 * (b1 + 2 * (b2 + b3) + b4)
    return params["mu"] + 0.125 * h.transpose(1, 0, 2)


def trial(panel, stats, kind, bits, rate, iterations, verbose=False):
    r = width(bits)
    center = stats[0]

    def obj(rounded):
        def fn(params, x, y):
            p = rounded_par(params, bits) if rounded else params
            return mx.mean(mx.square(forward(p, x, kind) - y))

        return fn

    def measure(params):
        wire = encode(python_params(params), center, kind, bits)
        return rrse(panel.yv, solve(wire, panel.xv)), wire

    best, log = optimize(
        panel.x - center,
        panel.y,
        init(stats, r),
        obj,
        measure,
        seed=SEED,
        iterations=iterations,
        rate=rate,
        batch=128,
        verbose=verbose,
    )
    return best, {"width": r, "bits": bits, "rate": rate, "selection_error": best[0], "log": log}


def moment_fit(panel, stats, kind, rate, iterations=STEPS_FIT):
    if complete(panel.name, CAP, kind):
        return
    winner, trials = (np.inf, None), []
    for b in (8, 6, 4):
        print("fit", panel.name, kind, b, flush=True)
        result, details = trial(panel, stats, kind, b, rate, iterations)
        if result[0] < winner[0]:
            winner = result
        trials.append(details)
        mx.clear_cache()
    dst = record_path(panel.name, CAP, kind)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(winner[1])
    method, bits, _, val = read(winner[1])
    assert method == kind
    r = val["b"].shape[-1]
    save_json(
        log_path(panel.name, CAP, method),
        {
            "method": kind,
            "panel": panel.name,
            "cap": CAP,
            "used": used(r, bits),
            "bits": bits,
            "width": r,
            "writer_rrse": winner[0],
            "trials": trials,
            "iterations": iterations,
            "seed": SEED,
            "sha256": digest(dst),
        },
    )
    print("saved", panel.name, kind, bits, r, flush=True)


def extra_kv(panel):
    if complete(panel.name, CAP, "kv6"):
        return
    s = kv_spec(panel, CAP, 6)
    data, log = train(panel, s, CAP, iterations=STEPS_FIT, step_size=0.012, batch=128, seed=7539)
    publish(
        panel,
        CAP,
        "kv6",
        data,
        {
            "writer_rrse": min(t["writer_rrse"] for t in log),
            "trials": [{"width": s.m, "bits": 6, "rate": 0.012, "log": log}],
            "bits": 6,
            "width": s.m,
            "seed": 7539,
            "iterations": STEPS_FIT,
        },
    )
    mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", nargs="+", type=int, choices=BOOKS, default=BOOKS)
    p.add_argument("--kinds", nargs="+", choices=(*KINDS, "kv6"), default=(*KINDS, "kv6"))
    p.add_argument("--rate", type=float, default=0.003)
    a = p.parse_args()
    for b in a.books:
        panel = novel(b)
        stats = statistics(b, panel)
        for family in a.kinds:
            if family == "kv6":
                extra_kv(panel)
            else:
                moment_fit(panel, stats, family, a.rate)

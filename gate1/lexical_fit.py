"""Write the two types of DE records and matched maps from positional states only."""

import argparse
import json
from time import perf_counter

import mlx.core as mx
import numpy as np
from budget import Panel, encode_network, largest, neural_size
from common import OUTPUT, digest, save_json, verify
from fit import ITERATIONS, NETWORKS, RATES, SEED, complete, log_path, record_path
from lexical_data import HELD, WIDTH, states
from lexical_train import path
from modulated import HEADER, KINDS
from modulation_fit import recover
from network import clip_feedback, forward, initial_adam, initialize, python_params, qat
from optimize import adam
from record import STEPS, Payload, grid, integrate, read_flow, restore
from static import rrse

HALO = 4 * STEPS
CORE = 1024
WINDOWS = 8
SPAN = 256


def panel(book):
    y = states(book)[None]
    n = y.shape[1]
    x = grid(n, WIDTH)
    limit = json.loads((OUTPUT / "lexical-shared.json").read_text())[book]["cap"]
    return Panel(f"word-{book}", x, y, x, y, 1, n), limit


def model(kind, part):
    info = json.loads((OUTPUT / f"lexical-{kind}.json").read_text())
    with np.load(verify(path(kind, part), info[part]["sha256"])) as bank:
        return {key: bank[key] for key in bank.files}


def write(name, method, data, used, **report):
    cap = len(data)
    dst = record_path(name, cap, method)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    save_json(
        log_path(name, cap, method),
        {
            "panel": name,
            "method": method,
            "cap": cap,
            "used": used,
            "sha256": digest(dst),
            **report,
        },
    )
    print("saved", name, method, used, cap, flush=True)


def fit_field(p, cap, kind):
    wire, stats = recover(p.y[0], cap, kind, "state", model(kind, "reader"), model(kind, "writer"))
    write(p.name, kind, wire, HEADER.size + HEADER.unpack_from(wire)[-2], **stats)


def subset(n):
    start = np.arange(WINDOWS) * n // WINDOWS
    return (start[:, None] + np.arange(-HALO, SPAN + HALO)) % n


def select(wire, p):
    s = Payload(wire).spec
    samples = subset(s.sites)
    positions = samples[:, HALO:-HALO].ravel()
    if s.kind == "flow":
        a, drive = read_flow(wire, None)
        pred = integrate(a, drive[0, samples])[:, HALO:-HALO, : s.d].reshape(-1, s.d)
    else:
        r = Payload(wire)
        b, c = r.weights(1, s.m, s.p), r.array(1, s.m)
        a, bias = r.weights(1, s.d, s.m), r.array(1, s.d)
        r.done()
        fn = np.sin if s.kind == "sine" else np.tanh
        pred = fn(p.x[0, positions] @ b[0].T + c) @ a[0].T + bias
    return rrse(p.y[0, positions], pred)


def fit_window(p, s, cap, steps):
    """Fit contiguous interiors, preserving wraparound and the global position basis."""
    start = perf_counter()
    x, y = (mx.array(t, mx.float32) for t in (p.x, p.y))
    gen = np.random.default_rng(SEED + 11)
    state = initial_adam(initialize(s, p, SEED))
    offsets = mx.arange(-HALO, CORE + HALO)
    mx.eval(state, x, y, offsets)
    best = (np.inf, None)
    curve = []

    def step(quantized):
        def objective(params, inputs, target):
            w = qat(params, s) if quantized else params
            pred = forward(w, inputs, s)
            return mx.mean(mx.square(pred[:, HALO:-HALO] - target))

        return adam(objective)

    update = step(False)
    boundary = steps * 2 // 3
    rate = RATES["task"][s.kind]
    for i in range(steps + 1):
        if s.kind == "flow" and i and i % 20 == 0:
            state = clip_feedback(state)
        if i % max(1, steps // 10) == 0 or i in (boundary, steps):
            wire = encode_network(s, python_params(state[0]), cap)
            value = select(wire, p)
            if not np.isfinite(value):
                raise ArithmeticError("Invalid endpoint")
            if value < best[0]:
                best = value, wire
            curve.append({"step": i, "seconds": perf_counter() - start, "selection": value})
        if i == steps:
            break
        if i == boundary:
            update = step(True)
            state = initial_adam(state[0])
        if i < boundary:
            t, total, peak = i + 1, boundary, rate
        else:
            t, total, peak = i - boundary + 1, steps - boundary, rate * 0.2
        lr = peak * (0.55 + 0.45 * np.cos(np.pi * t / total))
        lr *= np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        ids = (int(gen.integers(p.sites)) + offsets + p.sites) % p.sites
        state, loss = update(state, x[:, ids], y[:, ids[HALO:-HALO]], mx.array(lr, mx.float32))
        mx.eval(state, loss)
    return best, curve


def fit_network(p, cap, kind, smoke):
    winner = (np.inf, None)
    log = []
    for bits in (8, 4):
        spec = largest(p, kind, bits, cap)
        if spec is None:
            continue
        print("fit", p.name, kind, bits, spec.m, flush=True)
        (score, wire), curve = fit_window(p, spec, cap, smoke or ITERATIONS)
        assert Payload(wire).used == neural_size(spec)
        log.append({"bits": bits, "m": spec.m, "curve": curve})
        if score < winner[0]:
            winner = score, wire
        mx.clear_cache()
    key, wire = winner
    pred = restore(wire)
    ids = subset(p.sites)[:, HALO:-HALO].ravel()
    np.testing.assert_allclose(rrse(p.y[:, ids], pred[:, ids]), key, atol=1e-10)
    if not smoke:
        write(
            p.name,
            kind,
            wire,
            Payload(wire).used,
            selection=key,
            writer_rrse=rrse(p.y, pred),
            trials=log,
        )
    else:
        print("smoke", kind, "ok", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--books", choices=HELD, nargs="+", default=HELD)
    q.add_argument("--kinds", choices=NETWORKS + KINDS, nargs="+", default=NETWORKS + KINDS)
    q.add_argument("--smoke", type=int)
    args = q.parse_args()
    for b in args.books:
        p, cap = panel(b)
        for k in args.kinds:
            if complete(p.name, cap, k) and not args.smoke:
                continue
            if k in KINDS:
                if not args.smoke:
                    fit_field(p, cap, k)
            else:
                fit_network(p, cap, k, args.smoke)
            mx.clear_cache()

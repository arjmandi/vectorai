"""Optimization of binary coefficients for a frozen family, given states only."""

import argparse
import json
from time import perf_counter

import mlx.core as mx
import numpy as np
from budget import cap_for
from common import OUTPUT, TASKS, digest, save_json, verify
from fit import complete, log_path, record_path
from hidden import READER, trajectory_path
from modulated import HEADER, KINDS, LOSSES, MODES, WIDTH, encode, layout, solve
from modulation_train import endpoint, losses, path, propose, signs, straight
from network import initial_adam
from optimize import adam
from pairs import path as paired_path
from static import rrse

ITERATIONS = 240
PASSES = 2


def model(kind, objective, part):
    info = json.loads((OUTPUT / f"mod-{kind}-{objective}.json").read_text())
    with np.load(verify(path(kind, objective, part), info[part]["sha256"])) as bank:
        return {key: bank[key] for key in bank.files}


def models():
    for k in KINDS:
        for obj in LOSSES:
            yield k, obj, method_name(k, obj)


def method_name(kind, obj):
    return f"mod_{kind}_{obj}"


def collections(tasks=TASKS, sides=(0, 1)):
    hashes = json.loads((OUTPUT / "states-test.json").read_text())
    for t in tasks:
        z = np.load(verify(trajectory_path(t, "test"), hashes[str(t)]["sha256"]))
        yield f"task-{t}-test", z, cap_for(t, 2)
    if sides:
        meta = json.loads((OUTPUT / "paired-inputs.json").read_text())
        for s in sides:
            z = np.load(verify(paired_path(s), meta["sides"][s]["sha256"]))
            yield f"paired-{s}", z, meta["cap"]


def source(target):
    n = len(target)
    return mx.array(np.pad(target, ((0, -n % 4), (0, 0))).reshape(1, -1, WIDTH), mx.float32)


def recover(target, cap, kind, obj, public, inverse, *, iterations=ITERATIONS, passes=PASSES):
    start = perf_counter()
    n = len(target)
    count = min((cap - HEADER.size) * 8, ((n + 3) // 4) * MODES)
    active = layout(n, count)
    y = source(target)
    mask = mx.array(active[None], mx.float32)
    keep = mx.array((np.arange(active.shape[0] * 4) < n).astype(np.float32))
    decoder = mx.array(np.load(READER), mx.float32)
    weights = {k: mx.array(t, mx.float32) for k, t in public.items()}
    inv = {k: mx.array(t, mx.float32) for k, t in inverse.items()}
    logits = propose(inv, y)
    mx.eval(weights, logits, decoder, keep, y, mask)

    def by_site(c, y):
        pred = endpoint(weights, c, kind).reshape(-1, 24)
        return (losses(pred, y.reshape(-1, 24), decoder, obj) * keep).reshape(-1, 4).sum(
            axis=-1
        ) / 4

    def objective(params, y, mask):
        return mx.mean(by_site(straight(params["c"]) * mask, y))

    measure = mx.compile(by_site)
    update = adam(objective)
    current = signs(logits) * mask
    proposal = float(mx.mean(measure(current, y)))
    winner = proposal, current
    state = initial_adam({"c": mx.clip(logits, -1.0, 1.0) * 0.35})
    for i in range(iterations):
        lr = 0.055 * (0.55 + 0.45 * np.cos(np.pi * (i + 1) / iterations))
        lr *= np.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1))
        new_state, value = update(state, y, mask, mx.array(lr, mx.float32))
        mx.eval(new_state, value)
        if float(value) < winner[0]:
            winner = float(value), signs(state[0]["c"]) * mask
            mx.eval(winner[1])
        state = new_state
    final = signs(state[0]["c"]) * mask
    score = float(mx.mean(measure(final, y)))
    if score < winner[0]:
        winner = score, final
    relaxed, current = winner
    base = measure(current, y)
    accepted, flips = 0, 0
    sites = mx.arange(active.shape[0])
    columns = mx.arange(MODES)
    for it in range(passes):
        for j in range(MODES) if not it % 2 else reversed(range(MODES)):
            for phase in range(4):
                selection = sites % 4 == phase
                trial = mx.where(selection[:, None] & (columns[None, :] == j), -current, current)
                delta = measure(trial, y) - base
                improve = (delta + mx.roll(delta, 1) + mx.roll(delta, -1)) < 0
                changes = (selection & improve)[:, None] & (columns[None, :] == j)
                proposed = mx.where(changes, -current, current)
                new = measure(proposed, y)
                if float(mx.sum(new - base)) < -1e-6:
                    accepted += 1
                    flips += int(mx.sum(proposed != current))
                    current, base = proposed, new
    objective_final = float(mx.mean(base))
    if objective_final > min(relaxed, proposal) + 1e-5:
        raise ArithmeticError("Refinement increased total distortion")
    c = np.array(current[0])
    wire = encode(c, n, kind, obj, cap)
    z = solve(wire, **public)[0]
    gpu = np.array(endpoint(weights, current, kind)).reshape(-1, 24)[:n]
    discrepancy = float(np.max(np.abs(gpu - z)))
    if discrepancy > 0.001:
        raise ArithmeticError(f"Writer endpoint mismatch {discrepancy}")
    return wire, {
        "proposal": proposal,
        "straight_through": relaxed,
        "final": objective_final,
        "accepted": accepted,
        "flips": flips,
        "writer_rrse": rrse(target, z),
        "seconds": perf_counter() - start,
        "max_writer_deviation": discrepancy,
    }


def fit_collection(panel, y, cap, kind, obj):
    method = method_name(kind, obj)
    if complete(panel, cap, method):
        return
    print("fit", panel, method, flush=True)
    data, report = recover(
        y, cap, kind, obj, model(kind, obj, "reader"), model(kind, obj, "writer")
    )
    dst = record_path(panel, cap, method)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    save_json(
        log_path(panel, cap, method),
        {
            "panel": panel,
            "method": method,
            "cap": cap,
            "used": HEADER.size + HEADER.unpack_from(data)[-2],
            "sha256": digest(dst),
            **report,
        },
    )
    mx.clear_cache()
    print("saved", panel, method, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--losses", nargs="+", choices=LOSSES, default=LOSSES)
    p.add_argument("--tasks", nargs="*", type=int, choices=TASKS, default=TASKS)
    p.add_argument("--sides", nargs="*", type=int, choices=(0, 1), default=(0, 1))
    args = p.parse_args()
    for k in args.kinds:
        for loss in args.losses:
            for name, target, cap in collections(args.tasks, args.sides):
                fit_collection(name, target, cap, k, loss)

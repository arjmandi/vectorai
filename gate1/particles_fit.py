"""Fit exact nonlocal attention records against contextual state trajectories."""

import argparse
import json

import mlx.core as mx
import numpy as np
from common import TASKS, digest, save_json, verify
from fit import complete, log_path, record_path
from lexical_data import HELD
from modulation_fit import collections
from particles import KINDS, read, widest
from particles_data import cap_for_book, trajectory
from particles_train import SEED, train

BITS = (4, 6)
BATCH = 2048
ITERATIONS = 1800
RATE = 0.012
AMPLITUDE = 1.8
METHODS = tuple("particle_" + k for k in KINDS)


def panels(which):
    if "stories" in which:
        yield from collections(tasks=TASKS, sides=())
    if "pairs" in which:
        yield from collections(tasks=(), sides=(0, 1))
    if "words" in which:
        for b in HELD:
            yield f"whole-{b}", trajectory(b), cap_for_book(b)


def single(name, target, cap, kind, bits):
    d = 8 if target.shape[1] == 24 else 16
    s = widest(kind, bits, target.shape[1], d, len(target), cap)
    label = f"particle_{kind}_{bits}"
    saved = record_path(name, cap, label)
    if not complete(name, cap, label):
        print("fit", name, kind, bits, s.p, s.used, flush=True)
        (score, wire), trace = train(
            target,
            s,
            cap,
            iterations=ITERATIONS,
            batch=BATCH,
            seed=SEED,
            verbose=True,
            checks=6,
            amplitude=AMPLITUDE,
            rate=RATE,
            correction=True,
        )
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(wire)
        save_json(
            log_path(name, cap, label),
            {
                "panel": name,
                "method": label,
                "cap": cap,
                "sha256": digest(saved),
                "used": s.used,
                "bits": bits,
                "p": s.p,
                "target_width": s.a,
                "head_dimension": s.d,
                "positions": s.n,
                "seed": SEED,
                "batch": min(BATCH, len(target)),
                "rate": RATE,
                "amplitude": AMPLITUDE,
                "iterations": ITERATIONS,
                "writer_rrse": score,
                "trace": trace,
            },
        )
        mx.clear_cache()
    info = json.loads(log_path(name, cap, label).read_text())
    wire = verify(saved, info["sha256"]).read_bytes()
    restored, par = read(wire)
    if restored != s or len(wire) != cap or not np.any(par["v"][:, -s.p :]):
        raise ValueError("Invalid attention model")
    return info, wire


def fit(name, target, cap, kind):
    method = "particle_" + kind
    if complete(name, cap, method):
        return
    results = [single(name, target, cap, kind, bits) for bits in BITS]
    entry, data = min(results, key=lambda t: t[0]["writer_rrse"])
    path = record_path(name, cap, method)
    path.write_bytes(data)
    if digest(path) != entry["sha256"]:
        raise ArithmeticError("Record changed")
    save_json(
        log_path(name, cap, method),
        {
            **entry,
            "method": method,
            "trials": [t[0] for t in results],
        },
    )
    print("saved", name, kind, entry["bits"], entry["used"], flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument(
        "--panels",
        nargs="+",
        choices=("stories", "pairs", "words"),
        default=("stories", "pairs", "words"),
    )
    q.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    q.add_argument("--only", nargs="+")
    args = q.parse_args()
    for name, y, cap in panels(args.panels):
        if args.only and name not in args.only:
            continue
        for kind in args.kinds:
            fit(name, y, cap, kind)

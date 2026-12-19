"""Reproducible writers. Fit and serialize without importing any test-answer reader."""

import argparse
import json
from time import perf_counter

import numpy as np
from attention import kv_spec, novel_controls
from budget import caps, largest, novel, semantic
from common import BOOKS, CACHE, OUTPUT, TASKS, digest, save_array, save_json, verify
from novels import original
from record import Payload, restore
from static import position_controls, public_dictionary, rrse

ITERATIONS = 3600
BATCH = 128
SEED = 7539
NETWORKS = ("flow", "sine", "tanh")
RATES = {
    "novel": {"flow": 0.003, "sine": 0.0025, "tanh": 0.0025, "kv": 0.012},
    "task": {"flow": 0.006, "sine": 0.008, "tanh": 0.003},
}
STORE = CACHE / "records"
LOGS = CACHE / "history"


def dict_path(bits):
    return CACHE / f"codebook-{bits}.npy"


def prepare_dictionaries():
    details = {}
    for bits in (4, 9, 10):
        path = dict_path(bits)
        save_array(path, public_dictionary(bits))
        details[bits] = {
            "sha256": digest(path),
            "bytes": path.stat().st_size,
            "shape": list(np.load(path, mmap_mode="r").shape),
        }
    save_json(OUTPUT / "shared-vq.json", details)


def dictionaries():
    details = json.loads((OUTPUT / "shared-vq.json").read_text())
    return {
        int(b): np.load(verify(dict_path(int(b)), info["sha256"])) for b, info in details.items()
    }


def base(name, cap, method):
    return f"{name}-{cap}-{method}"


def record_path(name, cap, method):
    return STORE / f"{base(name, cap, method)}.vde"


def log_path(name, cap, method):
    return LOGS / f"{base(name, cap, method)}.json"


def publish(panel, cap, method, data, info):
    wire = record_path(panel.name, cap, method)
    wire.parent.mkdir(parents=True, exist_ok=True)
    assert len(data) == cap
    payload = Payload(data)
    spec = payload.spec
    wire.write_bytes(data)
    entry = {
        "panel": panel.name,
        "cap": cap,
        "method": method,
        "used": payload.used,
        "sha256": digest(wire),
        "schema": spec.__dict__,
        **info,
    }
    save_json(log_path(panel.name, cap, method), entry)
    print(panel.name, cap, method, payload.used, "bytes", flush=True)


def complete(name, cap, method):
    path = log_path(name, cap, method)
    if not path.exists():
        return False
    info = json.loads(path.read_text())
    verify(record_path(name, cap, method), info["sha256"])
    return True


def fit_network(panel, cap, kind):
    from network import mx, train

    if complete(panel.name, cap, kind):
        return
    seed = SEED
    lr = RATES[panel.name.split("-")[0]][kind]
    trials = []
    best = (np.inf, None)
    for bits in (8, 4):
        spec = kv_spec(panel, cap, bits) if kind == "kv" else largest(panel, kind, bits, cap)
        if not spec:
            continue
        print("fit", panel.name, cap, kind, bits, spec.m, flush=True)
        data, log = train(
            panel, spec, cap, iterations=ITERATIONS, step_size=lr, batch=BATCH, seed=seed
        )
        pred = restore(data, panel.xv if panel.groups > 1 else None)
        value = rrse(panel.yv, pred)
        assert np.isclose(value, min(t["writer_rrse"] for t in log), atol=1e-12)
        trials.append({"bits": bits, "width": spec.m, "selection_error": value, "log": log})
        if value < best[0]:
            best = (value, data)
        mx.clear_cache()
    publish(
        panel,
        cap,
        kind,
        best[1],
        {
            "writer_rrse": best[0],
            "trials": trials,
            "seed": seed,
            "iterations": ITERATIONS,
            "lr": lr,
            "batch": BATCH,
        },
    )


def baseline(panel, cap, inputs):
    key = "cluster" if panel.groups > 1 else "local_vq"
    if complete(panel.name, cap, key) and (LOGS / f"{panel.name}-{cap}-static.done").exists():
        return
    start = perf_counter()
    methods = (
        novel_controls(panel, cap, *inputs)
        if panel.groups > 1
        else position_controls(panel, cap, inputs)
    )
    duration = perf_counter() - start
    for name, data in methods.items():
        s = Payload(data).spec
        kwargs = {"dictionary": inputs[s.rank].astype(np.float64)} if name == "shared_vq" else {}
        pred = restore(data, panel.xv if panel.groups > 1 else None, **kwargs)
        publish(
            panel, cap, name, data, {"joint_seconds": duration, "writer_rrse": rrse(panel.yv, pred)}
        )
    (LOGS / f"{panel.name}-{cap}-static.done").touch()


def run(stage, subset, books, tasks):
    panels = [("novel", b) for b in books] + [("task", t) for t in tasks]
    for category, key in panels:
        panel = novel(key) if category == "novel" else semantic(key, "test")
        inputs = None
        if stage == "static":
            inputs = original(key) if category == "novel" else dictionaries()
        primary = 1 if category == "novel" else 0
        for i, cap in enumerate(caps(panel)):
            if subset != "all" and (i == primary) != (subset == "primary"):
                continue
            if stage == "static":
                baseline(panel, cap, inputs)
            elif stage == "flow":
                fit_network(panel, cap, "flow")
            else:
                for kind in ("tanh", "sine", "kv") if category == "novel" else ("tanh", "sine"):
                    fit_network(panel, cap, kind)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dictionaries", "flow", "static", "direct"))
    p.add_argument("--subset", choices=("primary", "secondary", "all"), default="all")
    p.add_argument("--books", nargs="*", type=int, choices=BOOKS, default=BOOKS)
    p.add_argument("--tasks", nargs="*", type=int, choices=TASKS, default=TASKS)
    opts = p.parse_args()
    if opts.stage == "dictionaries":
        prepare_dictionaries()
    else:
        run(opts.stage, opts.subset, opts.books, opts.tasks)

"""Original and static competitors on paired scenes. No questions or labels."""

import argparse
import json

import numpy as np
from budget import Panel
from common import CACHE, OUTPUT, TASKS, digest, save_array, save_json, verify
from fit import RATES, fit_network, log_path, publish, record_path
from hidden import trajectory_path
from pairs import path
from partition import HEADER, cost, create, radix
from partition_fit import table
from partition_local_fit import optimize
from record import grid
from static import assign, best, mean_record, position_svd, vq_records

BANK = CACHE / "paired-public.npy"
CLASSIC = ("mean", "local_vq", "scalar", "svd", "radix", "priority_local")
NETWORKS = ("flow", "tanh", "sine")


def paired_panel(side):
    cfg = json.loads((OUTPUT / "paired-inputs.json").read_text())
    y = np.load(verify(path(side), cfg["sides"][side]["sha256"]))[None]
    x = grid(y.shape[1], 24)
    return Panel(f"paired-{side}", x, y, x, y, 1, y.shape[1]), cfg["cap"]


def shared():
    cfg = json.loads((OUTPUT / "paired-inputs.json").read_text())
    n, cap = cfg["statements_each"], cfg["cap"]
    k = max(k for k in range(2, 65) if HEADER.size + cost(n, k) <= cap)
    # Only training data. A single bank for both sides, with its size reported.
    x = np.concatenate([np.load(trajectory_path(task, "train")) for task in TASKS])
    centers = table(x, k)
    save_array(BANK, centers)
    save_json(
        OUTPUT / "paired-shared.json",
        {"count": k, "sha256": digest(BANK), "bytes": BANK.stat().st_size},
    )


def save_other(panel, cap, method, wire, details):
    dst = record_path(panel.name, cap, method)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(wire)
    assert len(wire) == cap
    length = HEADER.unpack_from(wire)[-2] + HEADER.size
    save_json(
        log_path(panel.name, cap, method),
        {
            "panel": panel.name,
            "cap": cap,
            "method": method,
            "used": length,
            "sha256": digest(dst),
            "details": details,
        },
    )


def classic(panel, cap):
    from hidden import READER

    for name, method in [
        ("mean", mean_record(panel, cap)),
        ("local_vq", best(panel, vq_records(panel, cap))),
        ("scalar", best(panel, position_svd(panel, cap, direct=True))),
        ("svd", best(panel, position_svd(panel, cap))),
    ]:
        publish(panel, cap, name, method, {})
    z = panel.y[0]
    wire, detail = optimize(z, np.load(READER), cap)
    save_other(panel, cap, "priority_local", wire, detail)
    bank = np.load(BANK)
    k = len(bank)
    sym = assign(z, bank.astype(float))
    data = create(0, len(z), 24, cap, k, radix(sym, k))
    save_other(panel, cap, "radix", data, {"centers": k})


def run(stage):
    if stage == "classic":
        shared()
    for side in range(2):
        panel, cap = paired_panel(side)
        if stage == "classic":
            classic(panel, cap)
        else:
            RATES["paired"] = RATES["task"]
            for method in NETWORKS:
                fit_network(panel, cap, method)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("classic", "networks"))
    run(p.parse_args().stage)

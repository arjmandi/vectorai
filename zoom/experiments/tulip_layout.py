"""Causal layout comparison. Independent numerical checks on the same unlabeled examples."""

from dataclasses import replace

import mlx.core as mx
import numpy as np

from src.petal import check
from src.petal_compare import deviations
from src.petal_device import prepare, run
from src.petal_gather import gather, measure
from src.petal_layout import Layout, groups
from src.tulip import LABELS, source
from src.velocity_store import check_seals

from .tulip_pilot import device, read, write

EXPANDED = 1792


def check_other(net, rows, weights):
    checks = []
    for j, d in groups(rows, 512, EXPANDED):
        if len(d.leaves) < 2:
            continue
        layout = Layout.make(d)
        base = gather(net, d, weights, layout)
        mx.eval(base)
        for side in sorted({0, len(d.leaves) // 2, len(d.leaves) - 1}):
            k = d.leaves[side]
            ids = d.ids.copy()
            other = ~d.mask[k]
            ids[other] = (ids[other] + 35771) % 151643
            pair = replace(d, ids=ids)
            changed = gather(net, pair, weights, layout)
            mx.eval(changed)
            e = np.abs(np.asarray(changed) - np.asarray(base))
            checks.append(
                dict(
                    start=j,
                    leaf=side,
                    block=len(d.ids),
                    masked=int(other.sum()),
                    protected=float(e[side].max()),
                    moved=float(e.max()),
                    different=int((e[side] != 0).sum()),
                )
            )
        if len(checks) >= 9:
            break
    check(checks and all(v["different"] == 0 for v in checks))
    return checks


def main():
    check_seals(
        "PETAL-PLAN",
        "PETAL-CORE",
        "PETAL-ROTATION",
        "PETAL-CHECKS",
        "PETAL-LAYOUT-PLAN",
        "PETAL-LAYOUT-CODE",
        "TULIP-PLAN",
        "TULIP-INPUT-CODE",
        "TULIP-INPUTS-PILOT",
        "TULIP-PILOT-CODE",
        "TULIP-PILOT",
        "TULIP-LAYOUT-CODE",
    )
    (r,) = read("inputs_pilot")
    d, rows = source(r["book"], r["sha"], "fine")
    selected = []
    for a, b in zip(d["edges"], d["edges"][1:], strict=False):
        selected.extend([rows[a], rows[(a + b) // 2], rows[b - 1]])
    grid = [rows[i] for i in np.flatnonzero(d["items"][:, -1] <= 2)]
    check(len(selected) == 48 and len(grid) == 258)
    net, log = device()
    print(log, flush=True)
    table = prepare(net, LABELS)
    measure(net, selected[:3], table, 512, EXPANDED)
    checks = check_other(net, grid, table)
    out = []
    for item, sample, reference in (("pilot", selected, "separate"), ("grid", grid, "pad")):
        baseline = None
        for mode, cap in [
            (reference, 1024),
            ("tree", 512),
            ("gather", 256),
            ("gather", 512),
            ("gather", 768),
            ("reverse", 512),
        ]:
            mx.reset_peak_memory()
            if mode in ("gather", "reverse"):
                v = sample if mode == "gather" else sample[::-1]
                obs, charge = measure(net, v, table, cap, EXPANDED)
                if mode == "reverse":
                    obs = obs[::-1]
            else:
                obs, charge = run(net, sample, table, cap, mode)
                charge["attention"] = charge["physical"]
                charge["largest"] = charge["peak"]
            if mode == reference:
                baseline = obs
            r = dict(
                sample=item,
                method=mode,
                cap=cap,
                **charge,
                maximum=mx.get_peak_memory(),
                **deviations(baseline, obs),
            )
            out.append(r)
            print(
                item,
                mode,
                cap,
                r["physical"],
                r["attention"],
                round(r["elapsed"], 2),
                r["changed"],
                r["max_margin"],
                r["maximum"],
                flush=True,
            )
            mx.clear_cache()
    write("layout", out)
    write("isolated", checks)
    print("verified", len(out), len(checks), flush=True)


if __name__ == "__main__":
    main()

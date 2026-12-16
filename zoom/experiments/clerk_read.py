"""One process, one policy. Return all three resolutions for each new request."""

import argparse
import csv
import json
import resource

import mlx.core as mx
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.clerk import HOME, methods, sequence
from src.clerk_device import Reader, tick
from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import DIR
from src.enumeration_addresses import encode, unpack
from src.pupil_data import queries
from src.rungs_signals import order
from src.tally_choice import LEVELS, Decision
from src.tally_io import identity

from .pupil_select import SLOT

GRAFT = DIR / "graft"


def config(name):
    with (RESULTS / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def construct(mode, dtype=mx.float16):
    procedure = methods()[mode]
    d = None
    gates = []
    classes = []
    alpha = 0.0
    if procedure.teacher:
        my = "count" + str(procedure.depth)
        (row,) = [x for x in config("tally_selection") if x["method"] == my]
        d = Decision.parse(row)
    elif not procedure.old:
        my = "count" + str(procedure.depth)
        (row,) = [x for x in config("pupil_settings_" + procedure.family) if x["name"] == my]
        row["depth"] = SLOT[procedure.depth]
        d = Decision.parse(row)
    if procedure.both:
        classes = [
            CatBoostClassifier().load_model(str(GRAFT / f"fused_{k}.cbm"))
            for k in ("empty", "name")
        ]
    if procedure.adaptive:
        (held,) = config("graft_tilt")
        alpha = float(held["alpha"])
        keys = ("signed",) if procedure.family == "signed" else ("gain", "objection")
        gates = [CatBoostRegressor().load_model(str(GRAFT / f"{k}.cbm")) for k in keys]
    return Reader(procedure, d, gates, alpha, classes, dtype)


def path(k, mode, pilot=False):
    return HOME / ("pilot" if pilot else "test") / f"{k}-{mode}"


def assemble(blocks, rank, ids, n):
    if not np.array_equal(np.sort(rank), np.arange(n)):
        raise ValueError("Check sequence of requests")
    selected = np.zeros(n, bool)
    normalized = [[None] * n for _ in LEVELS]
    pos = 0
    for packed, purchases, metrics in blocks:
        size = metrics["n"]
        indices = rank[pos : pos + size]
        selected[indices] = purchases
        for line, (ptr, flat) in enumerate(packed):
            for i, spans in zip(indices, unpack(ptr, flat, size), strict=True):
                normalized[line][i] = spans
        pos += size
    if pos != n:
        raise ArithmeticError("Unserved request")
    data = dict(ordered=rank, selected=selected, ids=ids)
    for k, output in zip(LEVELS, normalized, strict=True):
        data[k + "_ptr"], data[k + "_flat"] = encode(output)
    return data


def run(k, mode, pilot=False, cpu=False):
    if cpu and not pilot:
        raise ValueError("Use the deployed device for measured jobs")
    if k == 0 and pilot:
        samples = queries("reserve")[:32]
    elif not pilot and (k, mode) in [(i, t) for i, _, t in sequence()]:
        samples = queries("valid")
    else:
        raise ValueError("Unexpected job")
    rank = order(samples)
    ordered = [samples[i].x for i in rank]
    mx.set_default_device(mx.cpu if cpu else mx.gpu)
    mx.set_cache_limit(192 * 1024**2)
    mx.reset_peak_memory()
    before = tick()
    service = construct(mode, mx.float32 if cpu else mx.float16)
    ready = tick()
    blocks = []
    for start in range(0, len(samples), 512):
        blocks.append(service.queue(ordered[start : start + 512], pilot))
    end = tick()
    output = assemble(blocks, rank, identity(samples), len(samples))
    elapsed = end - before
    receipts = [dict(index=j, **m) for j, (_, _, m) in enumerate(blocks)]
    sums = {k: sum(v[k] for v in receipts) for k in receipts[0] if k != "index"}
    meta = dict(
        rep=k,
        mode=mode,
        **sums,
        setup=ready - before,
        total=elapsed,
        peak=mx.get_peak_memory(),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if cpu:
        print("checked", mode, len(samples), int(output["selected"].sum()), flush=True)
        return
    root = path(k, mode, pilot)
    root.parent.mkdir(parents=True, exist_ok=True)
    file = root.with_suffix(".npz")
    np.savez(file, **output)
    meta["sha256"] = digest(file)
    root.with_suffix(".json").write_text(json.dumps(dict(metrics=meta, queues=receipts)))
    print("live", k, mode, len(samples), meta["upgrades"], round(elapsed, 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rep", type=int)
    p.add_argument("mode", choices=tuple(methods()))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    run(args.rep, args.mode, pilot=args.rep == 0, cpu=args.cpu)

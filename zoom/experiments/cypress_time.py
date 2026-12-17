"""The earlier exact schedule and two alternative synchronized pipelines."""

import csv
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from src import cypress_device as device
from src import squadshifts_device as base
from src.beacon import require
from src.cypress import MODES, choose
from src.data import CACHE, RESULTS, key, squad
from src.fir import select
from src.fir_device import create
from src.gather import Map
from src.native import extension
from src.queue_live import now
from src.velocity_store import check_seals

from .common import write
from .fir_time import index, joint, order, queries, signature


def records(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def inputs(stage):
    if stage != "check":
        return queries(stage == "pilot")
    data = squad("check")
    ix = sorted(range(len(data.ids)), key=lambda i: key("cypress." + data.ids[i]))
    asks = list(dict.fromkeys(data.queries[i] for i in ix))
    require(len(asks) >= 2053 + 16, "Need separate warm-up")
    return data.docs, asks[:2053], asks[-16:]


def measure(stage, modes, home):
    docs, asks, warm = inputs(stage)
    nets = base.models()
    op = Map()
    extension("fir")
    extension("gather")
    a, b, _ = create(home / "warm", nets, docs[:32], "overlap")
    for mode in ("serial", "parallel", "stream3", "two3"):
        device.run(a, b, warm, op, mode)
    mx.synchronize()
    del a, b
    folder = home / "full"
    reader, secondary, setup = create(folder, nets, docs, "overlap")
    sha = joint(index(folder))
    base_arrays = device.run(reader, secondary, asks, op, "serial").arrays()
    expected = {k: signature(v) for k, v in base_arrays.items()}
    require(len(expected) == 18, "Preparation schema")
    if stage in ("pilot", "tune"):
        prefix = "fir_pre_" if stage == "pilot" else "fir_"
        old = next(r for r in records(prefix + "prepare") if r["reader"] == "serial")
        old_index = next(r for r in records(prefix + "write") if r["writer"] == "serial")
        require(
            joint(expected) == old["sha256"] and sha == old_index["sha256"],
            "Original output changed",
        )
    times = []
    checks = []
    turns = 1 if stage == "pilot" else 3
    rng = np.random.default_rng(55092 + turns + len(asks))
    for run, slot, mode in order(modes, rng, turns):
        start = now()
        ready = device.run(reader, secondary, asks, op, mode)
        elapsed = now() - start
        z = ready.arrays()
        require(set(z) == set(expected), "Output missing")
        got = {k: signature(v) for k, v in z.items()}
        for name in sorted(z):
            x, y = z[name], base_arrays[name]
            require(x.shape == y.shape and x.dtype == y.dtype, "Type or shape changed")
            match = got[name] == expected[name]
            checks.append(
                dict(
                    reader=mode,
                    run=run,
                    field=name,
                    values=y.size,
                    equal=int(match),
                    changed=0 if match else np.count_nonzero(x != y),
                    maximum=0.0 if match else float(np.max(np.abs(x.astype(float) - y))),
                    sha256=got[name],
                )
            )
        row = dict(
            reader=mode,
            run=run,
            slot=slot,
            n=len(asks),
            docs=len(docs),
            tokens=setup["tokens"],
            index_sha=sha,
            seconds=elapsed,
            equal=int(got == expected),
            values=sum(v.size for v in z.values()),
            sha256=joint(got),
        )
        times.append(row)
        print(stage, mode, run, len(asks), row["equal"], elapsed, row["sha256"][:12], flush=True)
        del z, ready
    require(
        all(r["equal"] for r in times if r["reader"] in ("serial", "parallel")),
        "Cannot reproduce control",
    )
    return times, checks


def run(stage):
    check_seals(
        "FIR-CORE",
        "FIR-DEVICE",
        "FIR-PILOT",
        "FIR-TIME",
        "FIR-TIME-CODE",
        "CYPRESS-PLAN",
        "CYPRESS-CORE",
        "CYPRESS-DEVICE",
        "CYPRESS-CHECK",
        "CYPRESS-TIME-CODE",
    )
    modes = MODES
    if stage in ("tune", "check"):
        check_seals("CYPRESS-PILOT")
    if stage == "check":
        check_seals("CYPRESS-TUNE")
        selected, decision = choose(records("cypress_pilot_time"), records("cypress_tune_time"))
        require(
            [{k: str(v) for k, v in r.items()} for r in selected] == records("cypress_choice"),
            "Selection drift",
        )
        modes = tuple(dict.fromkeys(("serial", "parallel", decision.mode)))
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="cypress-") as root:
        times, checks = measure(stage, modes, Path(root))
    write("cypress_" + stage + "_time", times)
    write("cypress_" + stage + "_equal", checks)
    if stage == "tune":
        selected, decision = choose(records("cypress_pilot_time"), times)
        write("cypress_choice", selected)
        print(decision)
    if stage == "check":
        # Keep the tuning winner if exact, regardless of speed on the next sample.
        summary = select(times, modes, "reader")
        ok = next(r["eligible"] for r in summary if r["method"] == decision.mode)
        for r in summary:
            r["fastest"] = r.pop("chosen")
            r["chosen"] = int(r["method"] == (decision.mode if ok else "parallel"))
        write("cypress_transfer", summary)
        print([r for r in summary if r["chosen"]])


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in ("pilot", "tune", "check"), "Expected a stage")
    run(sys.argv[1])

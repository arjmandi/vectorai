"""Unmarked reader summaries and independent numerical checks."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.rowan_data import digest
from src.sumac_data import table
from src.tamarind import BLOCKS, DEPTHS, HOME, POOLS, SIDES, WIDTH, fingerprint
from src.tamarind_read import (
    anchors,
    audit,
    batches,
    forward,
    load_model,
    open_record,
    path,
    source,
)
from src.velocity_store import check_seals

from .common import write


def seal():
    check_seals(
        *[
            "TAMARIND-" + s
            for s in ("PLAN", "CORE", "INPUT-CODE", "INPUTS", "READ-PLAN", "READ-CORE", "READ-CODE")
        ]
    )


def confirm(name, rows, store):
    if store:
        write(name, rows)
    check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])
    print("checked", name, len(rows), flush=True)


def collect(model, part, side):
    import torch
    import transformers

    t = clock()
    x, freq = source(part, side)
    schedule = batches(x, side)
    shapes = []
    live = pad = 0
    y = np.empty((len(DEPTHS), len(POOLS), len(x.length), WIDTH), "e")
    seen = np.zeros(len(x.length), bool)
    for k, i in enumerate(schedule):
        inputs = x.pack(i, side, freq)
        shapes.append(inputs[0].shape)
        live += int(np.count_nonzero(inputs[0]))
        pad += int(inputs[0].size)
        check(not seen[i].any())
        y[:, :, i] = forward(model, inputs).astype("e")
        seen[i] = True
        if k % 20 == 0:
            print(part, side, k, len(schedule), round(clock() - t, 2), flush=True)
    check(seen.all() and np.isfinite(y).all())
    (r,) = [q for q in table("tamarind_inputs") if (q["part"], q["side"]) == (part, side)]
    check(live == int(r["active"]))
    f = path(part, side)
    with f.open("xb") as file:
        np.save(file, y)
    rec = dict(
        part=part,
        side=side,
        rows=len(x.length),
        steps=len(schedule),
        active=live,
        padded=pad,
        shapes=fingerprint(np.array(shapes, dtype="i")),
        values=fingerprint(y),
        sha=digest(f),
        bytes=f.stat().st_size,
        seconds=clock() - t,
        torch=torch.__version__,
        transformers=transformers.__version__,
    )
    check(np.array_equal(y, open_record(rec)))
    print("captured", part, side, live, pad, rec["seconds"], flush=True)
    return rec


def verify(model):
    rows = table("tamarind_record")
    check([(r["part"], r["side"]) for r in rows] == [(s, k) for s in BLOCKS for k in SIDES])
    checks = []
    for r in rows:
        part, side = r["part"], r["side"]
        x, freq = source(part, side)
        y = open_record(r)
        for k, i in anchors(x, side).items():
            test = forward(model, x.pack(i, side, freq)).astype("e")
            check(np.array_equal(test, y[:, :, i]))
            checks.append(
                dict(part=part, side=side, batch=k, rows=len(i), values=fingerprint(test))
            )
        print("verified", part, side, flush=True)
    return checks


def run(act):
    seal()
    check(act in ("pilot", "repeat", "export", "verify", "reopen"))
    model = load_model()
    if act in ("pilot", "repeat"):
        if act == "repeat":
            check_seals("TAMARIND-PILOT")
        ref = load_model(True)
        rows = [r for s in SIDES for r in audit(model, ref, s)]
        confirm("tamarind_pilot", rows, act == "pilot")
        return
    check_seals("TAMARIND-PILOT")
    if act == "export":
        HOME.mkdir(exist_ok=True, parents=True)
        rows = [collect(model, part, side) for part in BLOCKS for side in SIDES]
        confirm("tamarind_record", rows, True)
    else:
        check_seals("TAMARIND-RECORD")
        if act == "reopen":
            check_seals("TAMARIND-AUDIT")
        confirm("tamarind_audit", verify(model), act == "verify")


if __name__ == "__main__":
    run(*sys.argv[1:])

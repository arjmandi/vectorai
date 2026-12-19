"""Instrument the large model without allowing source or target text into a public report."""

import csv
import json
import sys
import time

import mlx.core as mx
import numpy as np

from src.folio_run import device
from src.orchid import ROOT, STAGES, ensure, path, read_probe, signature
from src.orchid_device import field, prepare, summarize
from src.velocity_store import check_seals


def table(name, rows):
    target = ROOT / "results" / ("orchid_" + name + ".csv")
    ensure(rows and not target.exists(), "Missing or existing record")
    with target.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def collect(stage):
    check_seals(
        "ORCHID-PLAN", "ORCHID-INPUT-CODE", "ORCHID-DEVICE", "ORCHID-INPUTS-" + stage.upper()
    )
    with (ROOT / "results" / ("orchid_inputs_" + stage + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    ensure(len(rows) == STAGES[stage] and all(x["stage"] == stage for x in rows))
    return rows


def loaded():
    net, t = device()
    mx.set_cache_limit(160 * 1024**2)
    return net, dict(seconds=t, model=mx.get_active_memory(), runtime=mx.__version__)


def capture(net, row):
    start = time.perf_counter()
    prefix, tails, labels, mask, _, _ = read_probe(row)
    mx.reset_peak_memory()
    d, memory, question = prepare(net, prefix, tails, labels)
    begin = time.perf_counter()
    values = field(net, d)
    adjoint = time.perf_counter() - begin
    begin = time.perf_counter()
    z, log = summarize(d, mask, values)
    read = time.perf_counter() - begin
    elapsed = time.perf_counter() - start
    peak = mx.get_peak_memory()
    budget = mx.get_active_memory()
    ensure(log["norm"] < 1e-4 and log["gauge"] < 1e-3, "A row changed total mass")
    ensure(z["features"].shape == (len(mask), 3, 4, 12))
    ensure(z["logits"].shape == (3, len(labels)) and z["score"].shape == (3,))
    ensure(np.max(np.abs(z["features"][mask.sum(1) == 0]), initial=0) == 0)
    ensure(np.min(z["features"][:, :, :, 0]) >= 0 and np.max(z["features"][:, :, :, 2]) < 1.0001)
    return z, dict(
        **row,
        **log,
        prefix_seconds=memory,
        questions=question,
        adjoint=adjoint,
        features=read,
        elapsed=elapsed,
        peak=peak,
        active=budget,
    )


def observed(net, row):
    f = path(row["part"], int(row["index"]), "field")
    info = f.with_suffix(".json")
    if info.exists():
        r = json.loads(info.read_bytes())
        ensure(all(r[k] == v for k, v in row.items()) and r["values"] == signature(f))
        return r
    z, r = capture(net, row)
    temp = f.with_suffix(".pending.npz")
    np.savez(temp, **z)
    temp.replace(f)
    r.update(values=signature(f), bytes=f.stat().st_size)
    temp = info.with_suffix(".partial")
    temp.write_text(json.dumps(r))
    temp.replace(info)
    return r


def run(stage):
    net, details = loaded()
    print("loaded", details, flush=True)
    rows = collect(stage)
    total = time.perf_counter()
    report = []
    for j, row in enumerate(rows):
        if j % 32 == 0:
            mx.clear_cache()
        info = observed(net, row)
        report.append(info)
        if j < 3 or (j + 1) % 10 == 0 or j + 1 == len(rows):
            print(
                stage,
                j + 1,
                row["part"],
                row["index"],
                round(info["elapsed"], 3),
                round(info["peak"] / 1e9, 3),
                round(time.perf_counter() - total, 2),
                flush=True,
            )
    table("capture_" + stage, report)
    table(
        "device_" + stage,
        [dict(stage=stage, articles=len(rows), **details, run=time.perf_counter() - total)],
    )


if __name__ == "__main__":
    run(sys.argv[1])

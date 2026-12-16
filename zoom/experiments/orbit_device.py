"""Repeat all 25 first-layer controls using the actual inference device, under new filenames."""

import csv
from math import isclose

import mlx.core as mx

from src.folio_data import FOLDER, ROOT, digest
from src.folio_handles import references
from src.folio_run import read_receipts
from src.orbit_first import build, evaluate

from .orbit_first import summarize, write


def verify(name):
    for line in (ROOT / name).read_text().splitlines():
        sha, path = line.split()
        if sha != digest((ROOT / path).read_bytes()):
            raise ArithmeticError("Unexpected change at " + path)


def cross(records, summary):
    source = ROOT / "results"
    with (source / "seam_first.csv").open() as f:
        other = {
            (int(v["article"]), int(v["head"])): v
            for v in csv.DictReader(f)
            if v["method"] == "interior"
        }
    with (source / "seam_first_pool.csv").open() as f:
        control = next(v for v in csv.DictReader(f) if v["method"] == "interior")
    with (source / "orbit_first_pool.csv").open() as f:
        cpu = {v["method"]: v for v in csv.DictReader(f)}
    key = "source_future_response"
    primary = next(v for v in summary if v["method"] == key)
    if len(other) != 32 or not isclose(
        primary["response"], float(control["relative"]), abs_tol=1e-4
    ):
        raise ArithmeticError("Unexplained GPU discrepancy in shared method")
    for v in records:
        if v["method"] != key:
            continue
        ref = other[v["article"], v["head"]]
        for field in ("norm", "error"):
            if not isclose(v[field], float(ref[field]), rel_tol=0.005, abs_tol=1e-6):
                raise ArithmeticError("Unexpected group error")
    return [
        dict(
            method=v["method"],
            cpu=float(cpu[v["method"]]["response"]),
            gpu=v["response"],
            change=v["response"] - float(cpu[v["method"]]["response"]),
            shared=float(control["relative"]) if v["method"] == key else "",
        )
        for v in summary
    ]


def main():
    from mlx_lm.utils import load_model

    from experiments.generate import check

    read_receipts(["PLAN", "INPUT-CODE", "INPUTS", "FIT-CODE", "READ-CODE", "SERVICE-CODE"])
    for k in (
        "ORBIT-FIRST-CODE",
        "ORBIT-FIRST",
        "ORBIT-DEVICE-PLAN",
        "ORBIT-DEVICE-CODE",
        "SEAM-FIRST",
    ):
        verify(k + ".sha256")
    check()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(96 * 1024**2)
    mx.random.seed(398970)
    model, _ = load_model(FOLDER, lazy=True)
    records = []
    for ref in references("train")[:4]:
        print("writing", ref.article, flush=True)
        mem = build(model, ref.open())
        if len(mem) != 25 or mem["full"].bank.key.dtype != mx.bfloat16:
            raise ValueError("Check first-layer cases")
        print("reading", ref.article, flush=True)
        rows = evaluate(model, ref.article, mem, ref.requests()["tails"])
        if len(rows) != len(mem) * 8:
            raise ValueError("Unexpected number of heads")
        records.extend(rows)
        print("done", ref.article, mx.get_peak_memory(), flush=True)
        del mem
    summary = summarize(records)
    pairs = cross(records, summary)
    write("gpu", records)
    write("gpu_pool", summary)
    write("devices", pairs)
    for r in summary:
        print(r["method"], round(r["response"], 6), round(r["rate"], 6), flush=True)


if __name__ == "__main__":
    main()

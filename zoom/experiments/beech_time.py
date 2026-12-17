"""Time the compact index and the decision starting from frozen endpoint scores."""

import gc
import sys
import time

import numpy as np

from src.beech import STEPS, STRATEGIES, prepare, run
from src.pine_data import receipt
from src.plum import READERS
from src.plum_time import audit, short
from src.rowan import check
from src.velocity_store import check_seals

from .common import tokens, write
from .plum_time import inputs


def orders(stage):
    rng = np.random.default_rng(2026121809)
    for _ in range(1 if stage == "pilot" else 5):
        yield tuple(map(str, rng.permutation(STRATEGIES)))


def require(stage):
    check(stage in ("check", "pilot"))
    check_seals(
        "BEECH-PLAN",
        "BEECH-CORE",
        "BEECH-TIME-CODE",
        "BEECH-CODE",
        "BEECH-PILOT",
        "BEECH-TEST",
        "PLUM-CORE",
        "PLUM-CHOICE",
        "PLUM-TIME-CODE",
        "PLUM-TIME-REPORT",
        "PLUM-" + stage.upper(),
    )
    if stage == "check":
        check_seals("BEECH-TIME-PILOT")
    # Require exact numerical compatibility before performance comparisons.
    for split in ("pilot", "check"):
        for r in receipt("beech_" + split + "_weights"):
            check(
                int(r["differences"]) == int(r["l1"]) == 0 and r["positive"] == r["native_positive"]
            )
        for r in receipt("beech_" + split + "_decisions"):
            check(int(r["identical"]) == int(r["n"]))


def measure(stage):
    require(stage)
    work, docs, ref, temps = inputs(stage)
    warm = short(work, min(13, len(work.pages)))
    small = prepare(warm, docs, tokens, np.unique(warm.pages))
    for method in STRATEGIES:
        out = run(small, warm, temps["word"], method)
        desired, _ = audit(ref, temps, "endpoint" if method == "endpoint" else "word", len(out))
        check(np.array_equal(out[:, :, :2], desired))
    del small
    gc.collect()
    pages = np.unique(work.pages) if stage == "pilot" else range(len(docs))
    start = time.perf_counter()
    lib = prepare(work, docs, tokens, pages)
    setup = time.perf_counter() - start
    payload, allocated = lib[0].bytes() + lib[1].nbytes, lib[0].retained() + lib[1].nbytes
    print("index", setup, payload, allocated, flush=True)
    records = []
    n = len(work.pages)
    for turn, names in enumerate(orders(stage)):
        for place, method in enumerate(names):
            start = time.perf_counter()
            out = run(lib, work, temps["word"], method)
            elapsed = time.perf_counter() - start
            base = method == "endpoint"
            desired, _ = audit(ref, temps, "endpoint" if base else "word", n)
            check(np.array_equal(out[:, :, :2], desired))
            stages = out[:, :, 2]
            records.append(
                dict(
                    stage=stage,
                    turn=turn,
                    place=place,
                    method=method,
                    pages=len(pages),
                    cases=n * len(READERS),
                    setup=0.0 if base else setup,
                    payload=0 if base else payload,
                    allocated=0 if base else allocated,
                    elapsed=elapsed,
                    eligible=int(out[:, :, 3].sum()),
                    actions=int(out[:, :, 10].sum()),
                    loads=int(out[:, :, 7].sum()),
                    **{label: int((stages == j).sum()) for j, label in enumerate(STEPS)},
                )
            )
            print(turn, place, method, round(elapsed, 6), int((stages > 0).sum()), flush=True)
    write("beech_time_" + stage, records)


if __name__ == "__main__":
    measure(sys.argv[1])

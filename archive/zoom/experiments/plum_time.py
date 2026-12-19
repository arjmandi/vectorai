"""Measure separate corpus preparation and score-to-address decoding costs."""

import gc
import sys
import time

import numpy as np

from src.pine_data import receipt
from src.plum import READERS
from src.plum_data import Offers
from src.plum_time import METHODS, audit, build, controls, schedule, short, solve
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .ash_read import open_collection
from .common import tokens, write
from .plum_read import file


def inputs(stage):
    temps = controls(receipt("plum_choice"))
    data, docs = open_collection(stage)
    work = Offers.load(stage, data, docs)
    (log,) = receipt("plum_" + stage + "_reads")
    check(log["sha256"] == digest(file(stage)))
    with np.load(file(stage)) as s:
        recorded = {k: s[k] for k in s.files}
    check(
        np.array_equal(work.pages, recorded["pages"])
        and np.array_equal(work.paid, recorded["paid"])
    )
    return work, docs, recorded, temps


def measure(stage):
    check(stage in ("check", "pilot"))
    check_seals(
        "PLUM-TIME-PLAN",
        "PLUM-TIME-CODE",
        "PLUM-CORE",
        "PLUM-CHOICE",
        "PLUM-READ-CODE",
        "PLUM-REPORT",
        "PLUM-" + stage.upper(),
    )
    if stage == "check":
        check_seals("PLUM-TIME-PILOT")
    work, docs, recorded, temps = inputs(stage)
    # Compile and exercise both decision kernels before any measured operation.
    warm = short(work, min(13, len(work.pages)))
    small, _ = build(warm, np.unique(warm.pages), docs, tokens)
    for name in METHODS:
        z, s = solve(warm, small, temps, name)
        ref, stops = audit(recorded, temps, name, len(z))
        check(np.array_equal(z, ref) and np.array_equal(s, stops))
    del small
    gc.collect()
    pages = np.unique(work.pages) if stage == "pilot" else range(len(docs))
    library, setup = build(work, pages, docs, tokens)
    print("prepared", len(pages), setup, flush=True)
    records = []
    n = len(work.pages)
    for turn, names in enumerate(schedule(1 if stage == "pilot" else 5)):
        for place, method in enumerate(names):
            t = time.perf_counter()
            out, status = solve(work, library, temps, method)
            elapsed = time.perf_counter() - t
            reference, stops = audit(recorded, temps, method, n)
            check(np.array_equal(out, reference) and np.array_equal(status, stops))
            init = (
                0 if method == "endpoint" else setup["position" if method == "position" else "word"]
            )
            log = dict(
                stage=stage,
                turn=turn,
                place=place,
                method=method,
                pages=len(pages),
                n=n,
                cases=n * len(READERS),
                same=int((out == reference).all(2).sum()),
                stopped=int(status.sum()),
                setup=init,
                elapsed=elapsed,
                **{k: int(a.sum()) for k, a in zip(READERS, status.T, strict=True)},
            )
            records.append(log)
            print(turn, place, method, round(elapsed, 4), log["stopped"], flush=True)
    write("plum_time_" + stage, records)


def summarize(verify):
    check_seals("PLUM-TIME-CODE", "PLUM-TIME-PILOT", "PLUM-TIME-CHECK", "PLUM-REPORT")
    scores = [r for r in receipt("plum_summary") if r["stage"] == "check" and r["rule"] == "word"]
    check(tuple(r["reader"] for r in scores) == READERS)
    results = []
    for stage in ("pilot", "check"):
        data = receipt("plum_time_" + stage)
        order = schedule(1 if stage == "pilot" else 5)
        check(tuple(r["method"] for r in data) == sum(order, ()))
        for i, r in enumerate(data):
            check(r["stage"] == stage and int(r["turn"]) == i // 8 and int(r["place"]) == i % 8)
            check(int(r["cases"]) == int(r["same"]) == int(r["n"]) * len(READERS))
            check(int(r["stopped"]) == sum(int(r[k]) for k in READERS))
            if stage == "check":
                check(int(r["n"]) == 2048 and int(r["pages"]) == 2020)
                for k, v in zip(READERS, scores, strict=True):
                    check(int(r[k]) == round(2048 * float(v.get(r["method"], 0))))

        def stats(name, data=data):
            h = [r for r in data if r["method"] == name]
            for k in h[0]:
                if k not in ("turn", "place", "elapsed"):
                    check(len({r[k] for r in h}) == 1)
            times = [float(r["elapsed"]) for r in h]
            return dict(
                method=name,
                cases=int(h[0]["cases"]),
                pages=int(h[0]["pages"]),
                stopped=int(h[0]["stopped"]),
                setup=float(h[0]["setup"]),
                median=float(np.median(times)),
                fastest=min(times),
                slowest=max(times),
            )

        main = stats("word")
        for method in METHODS:
            z = stats(method)
            results.append(
                dict(
                    stage=stage,
                    **z,
                    prepared=main["median"] / z["median"],
                    once=(main["setup"] + main["median"]) / (z["setup"] + z["median"]),
                )
            )
    if verify:
        check(receipt("plum_time_summary") == [{k: str(v) for k, v in r.items()} for r in results])
    else:
        write("plum_time_summary", results)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("pilot", "check"):
        measure(stage)
    else:
        summarize({"summarize": False, "verify": True}[stage])

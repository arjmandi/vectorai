"""Verify the comparison solely from the public numerical evidence."""

import sys

import numpy as np

from src.beech import STEPS, STRATEGIES
from src.pine_data import receipt
from src.plum import BITS, READERS
from src.rowan import check
from src.velocity_store import check_seals

from .beech_time import orders, require
from .common import write


def total(rows, k):
    return sum(int(r[k]) for r in rows)


def assess(stage):
    require(stage)
    prefix = "beech_" + stage + "_"
    blocks = receipt(prefix + "blocks")
    m = len(blocks)
    check(m == (17 if stage == "pilot" else 2020))
    check(len({int(r["page"]) for r in blocks}) == m)
    for r in blocks:
        n = int(r["positions"])
        b = min(n, 30)
        check(n <= 384 and int(r["intervals"]) == b * n - b * (b - 1) // 2)
        check(int(r["blocks"]) <= n <= int(r["slices"]) <= int(r["intervals"]))
        check(0 <= int(r["normalized"]) <= 30 * int(r["intervals"]))
    counts = {
        k: total(blocks, k)
        for k in (
            "terms",
            "positions",
            "intervals",
            "slices",
            "blocks",
            "distinct",
            "bytes",
            "normalized",
        )
    }
    # An additional array maps corpus addresses to the local page records.
    (log,) = receipt("yew_" + stage + "_inputs")
    payload = counts["bytes"] + 4 * int(log["docs"])
    tests = receipt(prefix + "weights")
    decisions = receipt(prefix + "decisions")
    check(len(tests) == len(BITS) * len(READERS) and len(decisions) == len(tests) * len(STRATEGIES))
    table = []
    lookup = {}
    for depth in BITS:
        w = [r for r in tests if int(r["depth"]) == depth]
        check(tuple(r["reader"] for r in w) == READERS)
        last = 0
        for method in STRATEGIES:
            v = [r for r in decisions if int(r["depth"]) == depth and r["method"] == method]
            check(tuple(r["reader"] for r in v) == READERS)
            for x, y in zip(w, v, strict=True):
                check(
                    int(x["legal"]) == int(y["eligible"]) and int(x["positive"]) <= int(x["legal"])
                )
                check(sum(int(y[k]) for k in STEPS) == int(y["n"]) == int(log["n"]))
            a = {k: total(v, k) for k in ("n", "identical", "loads", "eligible", "actions", *STEPS)}
            early = a["n"] - a["scanned"]
            check(early >= last and a["identical"] == a["n"] and a["actions"] <= a["eligible"])
            last = early
            lookup[depth, method] = a
            table.append(
                dict(
                    stage=stage,
                    depth=depth,
                    method=method,
                    **a,
                    positive=total(w, "positive"),
                    errors=total(w, "differences"),
                    early=early,
                )
            )
    data = receipt("beech_time_" + stage)
    check(tuple(r["method"] for r in data) == sum(orders(stage), ()))
    for i, r in enumerate(data):
        a = lookup[BITS[0], r["method"]]
        check(int(r["turn"]) == i // len(STRATEGIES) and int(r["place"]) == i % len(STRATEGIES))
        check(int(r["pages"]) == m and int(r["cases"]) == a["n"])
        check(all(int(r[k]) == a[k] for k in (*STEPS, "loads", "eligible", "actions")))
        check(
            int(r["allocated"])
            >= int(r["payload"])
            == (0 if r["method"] == "endpoint" else payload)
        )
        check(float(r["elapsed"]) > 0)
    setup = {float(r["setup"]) for r in data if r["method"] != "endpoint"}
    check(len(setup) == 1)
    init = setup.pop()
    earlier = {r["method"]: r for r in receipt("plum_time_summary") if r["stage"] == stage}
    old = float(earlier["histogram"]["median"])
    build = float(earlier["histogram"]["setup"])
    index = dict(
        stage=stage,
        pages=m,
        **counts,
        payload=payload,
        allocated=max(int(r["allocated"]) for r in data),
        setup=init,
        earlier=build,
        speed=build / init,
        intervals_per_slice=counts["intervals"] / counts["slices"],
    )
    perf = {
        method: [float(r["elapsed"]) for r in data if r["method"] == method]
        for method in STRATEGIES
    }
    elapsed = {k: float(np.median(v)) for k, v in perf.items()}
    cost = []
    for method, samples in perf.items():
        a = lookup[BITS[0], method]
        t = elapsed[method]
        init0 = 0.0 if method == "endpoint" else init
        cost.append(
            dict(
                stage=stage,
                method=method,
                cases=a["n"],
                early=a["n"] - a["scanned"],
                setup=init0,
                median=t,
                minimum=min(samples),
                maximum=max(samples),
                previous=old / t,
                first=(build + old) / (init0 + t),
                versus_every=elapsed["every"] / t,
                versus_max=elapsed["endpoint"] / t,
                old_max=float(earlier["endpoint"]["median"]) / t,
            )
        )
    return index, cost, table


def main(verify):
    check_seals("BEECH-REPORT-CODE", "BEECH-TIME", "BEECH-TIME-PILOT")
    evidence = {k: [] for k in ("index", "summary", "steps")}
    for stage in ("pilot", "check"):
        i, c, v = assess(stage)
        evidence["index"].append(i)
        evidence["summary"].extend(c)
        evidence["steps"].extend(v)
        print(stage, i, flush=True)
        print(c[4], flush=True)
    for k, data in evidence.items():
        name = "beech_" + k
        if verify:
            check(receipt(name) == [{a: str(v) for a, v in row.items()} for row in data])
        else:
            write(name, data)


if __name__ == "__main__":
    main({"export": False, "verify": True}[sys.argv[1]])

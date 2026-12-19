"""Verify the frozen actions against the live service, then price a full set of requests."""

import math
import sys

from src.glimpse_read import SELECTORS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_live import TASKS
from .glimpse_timing import ROUNDS, groups, times, total
from .reader_replay import compare, records

ERRORS = ("wrong", "stage", "cost", "visits", "gates")


def clocks(measured, services, books):
    batches = groups(measured, "book")
    ensure(set(batches) == set(books))
    for block in batches.values():
        u = groups(block, "round")
        ensure(sorted(int(x) for x in u) == list(range(ROUNDS)))
        for v in u.values():
            ensure(
                {x["method"] for x in v} == set(services)
                and sorted(int(x["slot"]) for x in v) == list(range(len(services)))
                and all(
                    math.isfinite(float(x["seconds"]))
                    and float(x["seconds"]) > 0.0
                    and x["task"] == "service"
                    for x in v
                )
            )
    return {f: times(v) for f, v in groups(measured, "method").items()}


def clock_table(prefix="glide_live_", methods=SELECTORS, tasks=TASKS, active="glide_test_summary"):
    inputs = groups(records(prefix + "answers"), "method")
    setup = groups(records(prefix + "setup"), "method")
    full = {x["method"]: x for x in records("glide_test_fixed") if int(x["cap"]) == 0}
    policy = {(x["method"], x["mode"]): x for x in records(active)}
    labels = {(f, k): f + "_" + k for f in methods for k in tasks}
    books = {x["book"] for x in inputs["order_full"]}
    ensure(len(books) == 15 and set(inputs) == set(labels.values()) and set(setup) == set(methods))
    bill = clocks(records(prefix + "costs"), labels.values(), books)
    baseline = bill["order_full"]["seconds"]
    data = []
    for (f, k), name in labels.items():
        v = inputs[name]
        opened = setup[f]
        for rows in (v, opened):
            ensure(len(rows) == 15 and {x["book"] for x in rows} == books)
        row = full[f] if k == "full" else policy[f, k]
        costs = {h: total(v, h) for h in ("queries", "words", "postings", "checks")}
        ensure(costs["queries"] == 949 and all(int(row.get(h, 0)) == t for h, t in costs.items()))
        errors = {h: total(v, h) for h in ERRORS}
        price = bill[name]
        good = not sum(errors.values()) and int(row.get("passes", 0))
        data.append(
            dict(
                method=f,
                mode=k,
                **costs,
                correct=row["correct"],
                top=row["top"],
                fraction=row["fraction"],
                **errors,
                error=max(float(x["error"]) for x in v),
                **price,
                speed=baseline / price["seconds"],
                own=bill[f + "_full"]["seconds"] / price["seconds"],
                micros=price["seconds"] * 1e6 / costs["queries"],
                passed=int(good and baseline >= 2 * price["seconds"]),
                setup=sum(float(x["seconds"]) for x in opened),
            )
        )
    return data


def run(export):
    check_seals("GLIDE-TEST", "GLIDE-LIVE", "GLIDE-CHOICE", "GLIDE-CLOCK-SCRIPT", "GLIMPSE-TIMING")
    k = "glide_live_clock"
    d = clock_table()
    if export:
        write(k, d)
    print(k, compare(records(k), d), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    run(bool(sys.argv[1:]))

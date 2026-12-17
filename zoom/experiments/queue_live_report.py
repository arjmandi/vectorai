"""Verify aggregate device bills and recompute paired intervals without local model weights."""

import sys
from itertools import combinations

from src.beacon import require
from src.beacon_record import PANELS
from src.queue_budget import order
from src.queue_receipts import check, report
from src.velocity_store import check_seals

from .common import write
from .reader_replay import compare, records


def verify_changes(rows, bills):
    tags = [
        (k + "-" + str(r["rep"]), r) for k, r in zip(order(rows[0]["panel"]), bills, strict=True)
    ]
    names = dict(tags)
    pairs = [
        (a, b)
        for a, b in combinations(names, 2)
        if "queue-1" in (a, b) or a.split("-")[0] == b.split("-")[0] or "eight-1" in (a, b)
    ]
    pairs.extend(("archive", k) for k in ("queue-1", "queue-2", "length-1", "bound-1", "bound-2"))
    for (a, b), row in zip(pairs, rows, strict=True):
        n = int(row["n"])
        require(
            (row["first"], row["second"]) == (a, b)
            and n == 10_000
            and all(
                0 <= int(row[k]) <= n
                for k in (
                    "trace",
                    "allowed",
                    "code",
                    "quote",
                    "proposals",
                    "reads",
                    "tokens",
                    "passage",
                    "output",
                )
            )
            and int(row["output"]) >= int(row["passage"])
            and 0 <= int(row["changed_raw"]) <= int(row["shared"]) <= 8 * n
            and 0 <= int(row["changed_span"]) <= int(row["shared"]),
            "Logically inconsistent differences",
        )
        if a != "archive":
            for key in ("trace", "allowed", "code"):
                require(
                    (names[a][key + "_sha"] == names[b][key + "_sha"]) == (int(row[key]) == 0),
                    "Inconsistent action fingerprint",
                )
            if names[a]["response_sha"] == names[b]["response_sha"]:
                require(
                    all(int(row[k]) == 0 for k in ("output", "reads", "tokens")),
                    "Different deliveries under the same hash",
                )


def main(export):
    check_seals(
        "QUEUE-LIVE-PLAN",
        "QUEUE-LIVE-BUDGET",
        "QUEUE-LIVE-DELIVERIES",
        "QUEUE-LIVE-GRADE-CODE",
        "QUEUE-LIVE-GRADES",
        "FAST-QUOTE-GPU",
    )
    solver = min(
        (float(r["median"]), r["method"].split("_")[1])
        for r in records("fast_quote_gpu_impact")
        if r["method"].startswith("float_")
    )[1]
    all_bills = []
    differences = records("queue_timed_paired")
    require({r["panel"] for r in differences} == set(PANELS), "Unexpected service")
    for p in PANELS:
        setup, bills, steps = [
            records("queue_timed_" + p + "_" + k) for k in ("indices", "services", "steps")
        ]
        check(p, setup, bills, steps, 10_000, solver)
        verify_changes([r for r in differences if r["panel"] == p], bills)
        all_bills.extend(bills)
    results = report(records("queue_timed_articles"), all_bills)
    for k, rows in results.items():
        name = "queue_timed_" + k
        if export:
            write(name, rows)
        print(k, compare(records(name), rows), flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["export"]), "Usage: [export]")
    main(len(sys.argv) == 2)

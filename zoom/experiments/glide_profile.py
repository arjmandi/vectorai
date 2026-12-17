"""Verify the frozen policy bills and independently aggregate all measurements."""

import math
import sys

from src.glimpse_read import SELECTORS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_fast import EXTRA, PHASES, PREFIX
from .glide_live import TASKS
from .glide_timing import ERRORS, clock_table
from .glimpse_timing import groups, total
from .reader_replay import compare, records


def table(rows, answers, other):
    names = {f + "_" + k for f, k in other}
    books = {x["book"] for x in answers}
    work = groups(rows, "task")
    ensure(set(work) == {"cold", "profile"} and books)
    outputs = []
    for mode, calls in sorted(work.items()):
        by = groups(calls, "book")
        ensure(set(by) == books)
        for bid, v in by.items():
            ensure({x["method"] for x in v} == names)
            ensure(sorted(int(x["rank"]) for x in v) == list(range(len(names))))
            queries = {int(r["queries"]) for r in answers if r["book"] == bid}
            ensure(len(queries) == 1 and {int(r["queries"]) for r in v} == queries)
        for f, v in sorted(groups(calls, "method").items()):
            for x in v:
                ensure(math.isfinite(float(x["seconds"])) and float(x["seconds"]) > 0)
                ensure(all(int(x[t]) >= 0 for t in PHASES))
                inner = sum(int(x[t]) for t in PHASES[:4])
                ensure(
                    (inner == 0) == (mode == "cold") and inner <= float(x["seconds"]) * 1e9 + 1000
                )
            outputs.append(
                dict(
                    task=mode,
                    method=f,
                    books=len(v),
                    queries=total(v, "queries"),
                    seconds=sum(float(r["seconds"]) for r in v),
                    **{t: total(v, t) for t in PHASES},
                )
            )
    counts = {(x["task"], x["method"]): x["hits"] + x["misses"] for x in outputs}
    ensure(all(counts["cold", f] == counts["profile", f] for f in names))
    return outputs


def replay(
    export, prefix=PREFIX, methods=SELECTORS, tasks=TASKS, active="glide_test_summary", other=EXTRA
):
    d = clock_table(prefix, methods, tasks, active)
    phases = table(records(prefix + "phases"), records(prefix + "answers"), other)
    ensure(all(max(int(r[k]) for k in ERRORS) == 0 and float(r["error"]) < 1.0e-8 for r in d))
    for k, data in (("clock", d), ("pieces", phases)):
        if export:
            write(prefix + k, data)
        print(prefix + k, compare(records(prefix + k), data), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    check_seals(
        "GLIDE-TEST",
        "GLIDE-CHOICE",
        "GLIDE-CLOCK-SCRIPT",
        "GLIMPSE-TIMING",
        "GLIDE-FAST-SERVICE",
        "GLIDE-FAST-LIVE",
        "GLIDE-FAST-REPORT",
    )
    replay(bool(sys.argv[1:]))

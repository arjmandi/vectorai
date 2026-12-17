"""Benchmark the frozen thresholds and the unaltered full reader on the same calls."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.glide import MODES
from src.glide_live import Live, reference, verify
from src.glimpse_read import SELECTORS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_routes import CHOICE, panel
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample
from .glimpse_live import ROUNDS, repeat

TASKS = ("full", *MODES)


def bench(trial, make=Live, paths="glide_live_", methods=SELECTORS, tasks=TASKS):
    check_seals(
        "GLIDE-CHOICE",
        "GLIDE-TEST",
        "GLIDE-SERVICE",
        "GLIMPSE-MODELS",
        "GLIMPSE-SERVICE",
        "GLIMPSE-READER",
    )
    choices = json.loads(CHOICE.read_bytes())
    p, old = panel("test")
    expected = {f + "_" + k: reference(p, f, old, choices, k) for f in methods for k in tasks}
    with np.load(FILE) as f:
        params = {v: f[v] for v in old["models"].values()}
    rounds = 1 if trial else ROUNDS
    rows = {k: [] for k in ("answers", "costs", "setup")}
    t0 = clock()
    t = 0
    for j, row in enumerate(collection("test")):
        bid = row["book"]
        book = reopen(row)
        prompts, right = sample("test", bid, book.n)
        idx = np.array([i for i, (b, _, _) in enumerate(p.items) if b == bid])
        ensure(np.array_equal(p.labels[idx], right + 1))
        calls = {}
        for f in methods:
            tag = old["models"].get(f)
            a = clock()
            s = make(book, f, params.get(tag), choices[f])
            elapsed = clock() - a
            rows["setup"].append(dict(book=bid, method=f, seconds=elapsed))
            for task in tasks:
                calls[f + "_" + task] = lambda s=s, task=task, prompts=prompts: [
                    s.serve(q, task) for q in prompts
                ]
        warm, times = repeat(calls, rounds, bid, "service")
        rows["costs"] += times
        report = verify(bid, prompts, idx, warm, expected)
        rows["answers"] += report
        mismatches = sum(
            x[k] for x in report for k in ("wrong", "stage", "cost", "visits", "gates")
        )
        t += len(idx)
        print(
            bid,
            j + 1,
            t,
            mismatches,
            max(x["error"] for x in report),
            round(clock() - t0, 3),
            flush=True,
        )
        if trial:
            ensure(mismatches == 0)
            return
    ensure(t == 949)
    for k, data in rows.items():
        write(paths + k, data)
    print("verified", t, {k: len(v) for k, v in rows.items()}, flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["trial"]))
    bench(bool(sys.argv[1:]))

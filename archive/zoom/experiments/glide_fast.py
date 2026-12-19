"""Clock the same 32 services on a fused implementation and audit warm and cold spelling costs."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.corroborate import stem
from src.glide_fast import Fast
from src.glide_live import Live, reference, verify
from src.glimpse_read import SELECTORS
from src.native import extension
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_live import TASKS
from .glide_routes import CHOICE, panel
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample
from .glimpse_live import ROUNDS, repeat

PREFIX = "glide_fast_"
PHASES = ("clear_ns", "parse_ns", "match_ns", "score_ns", "hits", "misses")
EXTRA = (("order", "full"), ("order", "free"), ("history", "full"))


def phases(bid, prompts, methods, services, expected, task, details):
    """Reuse no result. Time the entire unprofiled cold call before charging internal stages."""
    order = np.random.default_rng([4199, int(bid)]).permutation(len(methods))
    out = []
    for rank, i in enumerate(order):
        f, k = methods[i]
        key = f + "_" + k
        s = services[key]
        if task == "cold":
            s.engine.forget()
            stem.cache_clear()
        s.engine.counters()
        ask = s.profile if details else s.serve
        start = clock()
        ans = [ask(q, k) for q in prompts]
        elapsed = clock() - start
        counts = dict(zip(PHASES, s.engine.costs(), strict=True))
        ensure(ans == expected[key])
        out.append(
            dict(
                book=bid,
                method=key,
                task=task,
                rank=rank,
                queries=len(prompts),
                seconds=elapsed,
                **counts,
            )
        )
    return out


def run(
    trial,
    prefix=PREFIX,
    methods=SELECTORS,
    tasks=TASKS,
    choices_file=CHOICE,
    other=EXTRA,
    make=Fast,
):
    check_seals(
        "GLIDE-CHOICE",
        "GLIDE-TEST",
        "GLIDE-SERVICE",
        "GLIMPSE-MODELS",
        "GLIMPSE-SERVICE",
        "GLIMPSE-READER",
        "GLIDE-FAST-PLAN",
        "GLIDE-FAST-SERVICE",
    )
    choices = json.loads(choices_file.read_bytes())
    p, old = panel("test")
    expected = {f + "_" + k: reference(p, f, old, choices, k) for f in methods for k in tasks}
    with np.load(FILE) as f:
        params = {v: f[v] for v in old["models"].values()}
    extension("glide_fast")
    logs = {k: [] for k in ("answers", "costs", "setup", "phases")}
    count = 0
    start = clock()
    for j, item in enumerate(collection("test")):
        bid = item["book"]
        book = reopen(item)
        prompts, right = sample("test", bid, book.n)
        idx = np.array([i for i, (b, _, _) in enumerate(p.items) if b == bid])
        ensure(np.array_equal(p.labels[idx], right + 1))
        calls = {}
        services = {}
        for f in methods:
            tag = old["models"].get(f)
            for k in tasks:
                key = f + "_" + k
                a = clock()
                s = make(book, f, params.get(tag), choices[f])
                elapsed = clock() - a
                if k == "full":
                    logs["setup"].append(dict(book=bid, method=f, seconds=elapsed))
                services[key] = s
                calls[key] = lambda s=s, task=k, prompts=prompts: [
                    s.serve(q, task) for q in prompts
                ]
        warm, times = repeat(calls, 1 if trial else ROUNDS, bid, "service")
        logs["costs"] += times
        report = verify(bid, prompts, idx, warm, expected)
        logs["answers"] += report
        mismatches = sum(
            x[k] for x in report for k in ("wrong", "stage", "cost", "visits", "gates")
        )
        ensure(mismatches == 0 and max(x["error"] for x in report) < 1e-8)
        logs["phases"] += phases(bid, prompts, other, services, warm, "profile", True)
        logs["phases"] += phases(bid, prompts, other, services, warm, "cold", False)
        for f, k in other:
            direct = Live(book, f, params.get(old["models"].get(f)), choices[f])
            ensure([direct.serve(q, k) for q in prompts] == warm[f + "_" + k])
        count += len(idx)
        print(
            j + 1,
            bid,
            count,
            mismatches,
            max(x["error"] for x in report),
            round(clock() - start, 3),
            flush=True,
        )
        if trial:
            return
    ensure(count == 949)
    for k, data in logs.items():
        write(prefix + k, data)
    print("verified", count, {k: len(v) for k, v in logs.items()}, flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["trial"]))
    run(bool(sys.argv[1:]))

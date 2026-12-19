"""Time only the competing planners. The observation table is shared within each call."""

import platform
import random
import sys
from time import perf_counter as clock

import numpy as np

from src.alder import BINS, KINDS, calculate
from src.cedar import experiment
from src.data import RESULTS
from src.guten import check
from src.velocity_store import check_seals

from .alder_check import inputs, tasks
from .cedar_report import validate
from .common import write
from .reader_replay import records

SEED = 201263
REPS = 7
ORDER = [(x, m) for m in BINS for x in KINDS]


def group(kind, m, work, rule):
    return [calculate(kind, x, rule, m) for _, x, _ in work]


def schedule(n):
    rng = random.Random(SEED)
    for i in range(REPS):
        order = [(k, m) for k in range(n) for m in BINS]
        rng.shuffle(order)
        for k, m in order:
            methods = list(KINDS)
            rng.shuffle(methods)
            for s, name in enumerate(methods):
                yield i, k, m, s, name


def run():
    check_seals("ALDER-CHECK", "ALDER-TIME-CODE")
    check(not any((RESULTS / f"alder_{k}.csv").exists() for k in ("timing", "device")))
    (rules, _), (s, t, b, _, _) = inputs()
    cases = [tasks(s, t, b, a)[0] for a in rules]
    gold = {}
    time = clock()
    for i, (r, ws) in enumerate(zip(rules, cases, strict=True)):
        for m in BINS:
            experiment(r.signal, m)
            reference = group("sort", m, ws, r)
            for k in KINDS[1:]:
                results = group(k, m, ws, r)
                for out, q in zip(results, reference, strict=True):
                    out.verify(r.price, q.low)
            gold[i, m] = [z.plan for z in reference]
        print("warm", r.name, round(clock() - time, 2), flush=True)
    head = dict(
        seed=SEED,
        repeats=REPS,
        warm=clock() - time,
        cpu=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
    )
    rows = []
    for i, k, m, slot, method in schedule(len(rules)):
        r = rules[k]
        work = cases[k]
        start = clock()
        result = group(method, m, work, r)
        elapsed = clock() - start
        check(all(np.array_equal(v.plan, y) for v, y in zip(result, gold[k, m], strict=True)))
        rows.append(
            dict(
                repeat=i,
                method=r.name,
                bins=m,
                slot=slot,
                solver=method,
                decisions=sum(len(z.plan) for z in result),
                seconds=elapsed,
            )
        )
        del result
        if slot == 2:
            print(i, r.family, m, round(clock() - time, 2), flush=True)
    write("alder_timing", rows)
    write("alder_device", [head])


def report(raw, names, counts):
    data = {}
    for x, (rep, i, m, slot, k) in zip(raw, schedule(len(names)), strict=True):
        name = names[i]
        n = counts[name, m]
        check(
            (
                int(x["repeat"]),
                x["method"],
                int(x["bins"]),
                int(x["slot"]),
                x["solver"],
                int(x["decisions"]),
            )
            == (rep, name, m, slot, k, n)
        )
        elapsed = float(x["seconds"])
        check(elapsed > 0 and np.isfinite(elapsed))
        a = data.setdefault((name, m), np.zeros((REPS, len(KINDS))))
        a[rep, KINDS.index(k)] = elapsed
    for name in names:
        for m in BINS:
            a = data[name, m]
            check((a > 0).all())
            median = np.median(a, axis=0)
            fast = int(np.argmin(median[:2]))
            n = counts[name, m]
            for i, k in enumerate(KINDS):
                z = a[:, i]
                paired = a[:, fast] / z
                yield dict(
                    method=name,
                    bins=m,
                    solver=k,
                    decisions=n,
                    repeats=REPS,
                    seconds=median[i],
                    minimum=z.min(),
                    maximum=z.max(),
                    microseconds=median[i] * 1.0e6 / n,
                    reference=KINDS[fast],
                    ratio=median[fast] / median[i],
                    versus_sorted=median[0] / median[i],
                    paired=np.median(paired),
                    paired_min=paired.min(),
                    paired_max=paired.max(),
                )


def summary(verify):
    check_seals("ALDER-CHECK", "ALDER-TIME-CODE", "ALDER-TIMING", "CEDAR-CHOICE")
    if verify:
        check_seals("ALDER-COST")
    rows = records("alder_jobs")
    names = [r["method"] for r in records("cedar_validation") if int(r["selected"])]
    check(len(names) == 4)
    counts = {
        (k, m): sum(int(r["n"]) for r in rows if r["method"] == k and int(r["bins"]) == m)
        for k in names
        for m in BINS
    }
    out = list(report(records("alder_timing"), names, counts))
    check(len(out) == 36)
    validate("alder_cost", out, verify)


if __name__ == "__main__":
    check(sys.argv[1:] in (["run"], ["export"], ["verify"]))
    if sys.argv[1] == "run":
        run()
    else:
        summary(sys.argv[1] == "verify")

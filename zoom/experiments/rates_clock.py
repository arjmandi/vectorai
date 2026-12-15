"""Measure repeated numerical reads. Hash all native outputs outside the clocks."""

import gc
import hashlib
import sys
from time import perf_counter

from src.native import extension
from src.rates_clock import METHODS, RESTRICTED, STEPS, Solver, prices

from .common import write
from .rates_input import records


def digest(a, b):
    h = hashlib.sha256()
    h.update(a)
    h.update(b)
    return h.hexdigest()


def bench(job, fold, run, rank, name, values, ptr, menu):
    gc.collect()
    tick = perf_counter()
    op = Solver(name, values, ptr)
    build = perf_counter() - tick
    total = 0.0
    summary = []
    traces = []
    nbytes = 0
    active = 0
    for level, p in enumerate(menu, 1):
        before = perf_counter()
        a, b = op.read(p)
        cost = perf_counter() - before
        if len(a) != len(ptr) or len(b) != a[-1] or len(b) % 2:
            raise ValueError("Incomplete output")
        total += cost
        active += len(b)
        nbytes += a.nbytes + b.nbytes
        traces.append(
            dict(
                fold=fold,
                run=run,
                method=name,
                level=level,
                price=p,
                events=len(b),
                digest=digest(a, b),
                seconds=cost,
            )
        )
        if level in STEPS:
            summary.append(
                dict(
                    phase=job,
                    fold=fold,
                    run=run,
                    order=rank,
                    method=name,
                    restricted=int(name in RESTRICTED),
                    queries=len(ptr) - 1,
                    points=level,
                    tokens=len(values),
                    build_s=build,
                    read_s=total,
                    elapsed=build + total,
                    bytes_kept=op.nbytes,
                    bytes_returned=nbytes,
                    events=active,
                    diagnostic=op.rollup,
                )
            )
    return summary, traces


def main(job):
    if job not in ("pilot", "test"):
        raise ValueError(job)
    for name in ("rates", "rates_gate"):
        extension(name)
    flat = []
    traces = []
    menu = prices()
    if job == "pilot":
        menu = menu[:9]
    for fold in range(1 if job == "pilot" else 10):
        data = records(fold, "dev" if job == "pilot" else "test")
        for run in range(1 if job == "pilot" else 3):
            order = list(METHODS)
            if run % 2:
                order.reverse()
            at = (fold + run * 3) % len(order)
            order = order[at:] + order[:at]
            for rank, name in enumerate(order):
                summary, outputs = bench(
                    job, fold, run, rank, name, data["values"], data["ptr"], menu
                )
                flat.extend(summary)
                traces.extend(outputs)
            print(fold, run, len(traces), round(sum(r["seconds"] for r in traces), 3), flush=True)
    write(f"rates_{job}_clock", flat)
    write(f"rates_{job}_checks", traces)


if __name__ == "__main__":
    main(sys.argv[1])

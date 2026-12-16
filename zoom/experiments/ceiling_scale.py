"""Time the integer excess calculation and independent verifier only."""

import gc
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from src.ceiling import check
from src.native import extension
from src.velocity_store import check_seals

from .common import write

POWERS = (3, 6, 9, 12, 15, 18, 20, 22)


def measure(native, n, rep):
    t0 = perf_counter_ns()
    v, w, p = native.inputs(n)
    t1 = perf_counter_ns()
    order, diff, stats = native.solve(v, w)
    t2 = perf_counter_ns()
    record = native.verify(v, w, order, diff, p)
    t3 = perf_counter_ns()
    comp = 0
    if n <= 32768:
        t = perf_counter_ns()
        direct = native.quadratic(v, w)
        comp = perf_counter_ns() - t
        check(direct[0] == 0 and np.array_equal(np.diff(direct), diff), "Quadratic comparison")
    dig = sha256()
    for a in (v, w, order, diff):
        dig.update(memoryview(a).cast("B"))
    scale = 4 * n * n * 32 * 64 * 16
    return dict(
        n=n,
        events=16 * n,
        repeat=rep,
        input_ns=t1 - t0,
        tree_ns=t2 - t1,
        verify_ns=t3 - t2,
        quadratic_ns=comp,
        sha=dig.hexdigest(),
        penalty=p,
        denominator=scale,
        value=record["excess"] / scale,
        critical=record["critical_sum"] / (p * record["critical_count"]),
        verify_bytes=record.pop("payload"),
        **stats,
        **record,
    )


def main():
    check_seals("CEILING-PLAN", "CEILING-TEST-PLAN", "CEILING-SCALE-CODE")
    c = extension("ceiling")
    measure(c, 16, -1)
    results = []
    for power in POWERS:
        n = 1 << power
        for rep in range(3 if power <= 18 else 1):
            gc.collect()
            r = measure(c, n, rep)
            if rep:
                check(r["sha"] == results[-1]["sha"], "Changed result")
            results.append(r)
            print(n, rep, r["tree_ns"] * 1e-9, r["verify_ns"] * 1e-9, r["best_count"], flush=True)
    write("ceiling_scale", results)


if __name__ == "__main__":
    main()

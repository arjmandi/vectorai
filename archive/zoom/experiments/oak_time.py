"""Whole-curve computation on one CPU. Report values, sizes and exact gaps separately."""

import csv
import hashlib
import sys
import time

import numpy as np

from src.data import RESULTS
from src.oak import general, kernel
from src.rowan import check
from src.velocity_store import check_seals

from .common import write


def run(shape):
    seed = 235234
    n, b, rounds = shape
    g = np.random.default_rng(seed + 11 * n + b).integers(0, 100000001, (n, b), dtype="i")
    methods = {}
    if b == 2:
        methods["two"] = kernel().values
    if n <= 65536:
        methods["general"] = general().values
    if n <= 4096:
        methods["direct"] = kernel().reference
    actual = None
    durations = {k: [] for k in methods}
    for run in range(rounds):
        names = list(methods)
        r = run % len(names)
        for k in names[r:] + names[:r]:
            start = time.perf_counter_ns()
            values = methods[k](g)
            elapsed = (time.perf_counter_ns() - start) / 1.0e6
            check(len(values) == n * b + 1 and values[0] == 0 and values[-1] == g.sum())
            if actual is None:
                actual = values
            else:
                check(np.array_equal(values, actual))
            durations[k].append(elapsed)
            del values
    fingerprint = hashlib.sha256(memoryview(actual)).hexdigest()
    for k, times in durations.items():
        row = dict(
            n=n,
            b=b,
            scores=g.size,
            seed=seed + 11 * n + b,
            method=k,
            runs=len(times),
            first_ms=times[0],
            median_ms=float(np.median(times)),
            min_ms=min(times),
            max_ms=max(times),
            budgets=len(actual),
            input_bytes=g.nbytes,
            output_bytes=actual.nbytes,
            sha256=fingerprint,
        )
        print(k, n, b, len(times), round(row["median_ms"], 4), fingerprint[:10], flush=True)
        yield "time", row
    if b == 2:
        y, v, p = kernel().gaps(g)
        check(
            np.array_equal(actual, y)
            and np.all(np.diff(p, 2) <= 0)
            and (y >= v).all()
            and (2 * y <= p).all()
        )
        loss = y - v
        gap = p - 2 * y
        count = int((g[:, 1] > g[:, 0]).sum())
        check((loss > 0).sum() <= count and (gap > 0).sum() <= count)
        yield (
            "gap",
            dict(
                n=n,
                b=b,
                budgets=len(y),
                pairs=count,
                nested_worse=int((loss > 0).sum()),
                fractional_higher=int((gap > 0).sum()),
                maximum_loss=int(loss.max()),
                maximum_over=float(gap.max() / 2),
                mean_loss=float(loss.mean()),
                mean_over=float(gap.mean() / 2),
                maximum_ratio=float(np.max(loss[1:] / np.maximum(y[1:], 1))),
                mean_ratio=float(np.mean(loss[1:] / np.maximum(y[1:], 1))),
            ),
        )


def main(phase):
    check_seals("OAK-PLAN", "OAK-CORE", "OAK-VERIFIER", "OAK-AGREEMENT", "OAK-TIMER")
    # Compile before timing. Timings include sorting, allocation and result construction.
    kernel()
    general()
    lines = {"time": [], "gap": []}
    shapes = [
        (n, b, 11 if n <= 256 else 5 if n <= 1024 else 3)
        for n in (128, 256, 1024, 4096)
        for b in (2, 3, 4)
    ]
    shapes.extend([(65536, b, 1) for b in (2, 3, 4)])
    shapes.extend([(1 << k, 2, 1) for k in (20, 23)])
    for shape in shapes:
        for name, row in run(shape):
            lines[name].append(row)
    for k, output in lines.items():
        if phase == "export":
            write("oak_" + k, output)
        else:
            check(phase == "verify")
            with (RESULTS / f"oak_{k}.csv").open() as f:
                saved = list(csv.DictReader(f))
            for a, b in zip(saved, output, strict=True):
                check(
                    set(a) == set(b)
                    and all(a[key] == str(v) for key, v in b.items() if not key.endswith("_ms"))
                )
    print("verified", len(shapes), len(lines["time"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

"""Repeat matched queries on every algorithm. Disallow projection of an unrun dense time."""

import json
import resource
import sys
import time
from itertools import permutations

import numpy as np
import pandas as pd

from src.data import RESULTS

from .clock_tune import NAMES, PLAN, WIDTH, execute, match, setup
from .common import write

SMALL = (16, 64, 256, 1024, 4096)
BIG = (65536, 2**20)


def panels(key, parts, seed=7384):
    rng = np.random.default_rng(seed)
    if key == "library":
        indices = rng.choice(len(parts), 8, replace=False)
        start = np.r_[0, np.cumsum(parts[:, 2])]
        return [(int(j), int(rng.integers(max(1, start[j]), start[j + 1]))) for j in indices]
    return [(-1, int(j)) for j in rng.choice(parts[0, 2] - 1, 4, replace=False) + 1]


def verify(f, q, runs, rng):
    # The check includes every change on both sides, plus an independent random set.
    n = runs.count - 1
    points = np.unique(np.r_[0, n, runs.start[1:] - 1, runs.start[1:], rng.integers(0, n + 1, 96)])
    misses = tied = 0
    worst = 1.0
    distinct = False
    begin = time.perf_counter()
    span = 32 if f.n > 200000 else 64
    for start in range(0, len(points), span):
        use = points[start : start + span]
        truth, gap = f.exact(q, WIDTH, use.astype("d") * (256.0 / n))
        bad = np.any(truth != runs.get(use), 1)
        misses += int(bad.sum())
        tied += int((gap <= 5e-12).sum())
        worst = min(worst, float(gap.min()))
        distinct = distinct or bool((bad & (gap > 5e-12)).any())
    return dict(
        checked=len(points),
        miss=misses,
        ties=tied,
        mingap=worst,
        separated=distinct,
        seconds=time.perf_counter() - begin,
    )


def flush(key, timers, evidence):
    write("clock_compare_" + key, pd.DataFrame(timers).to_dict("records"))
    if evidence:
        write("clock_witness_" + key, evidence)


def compare(key):
    plan = json.loads(PLAN.read_bytes())[key]
    f, qs, parts, load = setup(key)
    rng = np.random.default_rng(86491)
    times = []
    checks = []
    requests = panels(key, parts)
    write(f"clock_compare_{key}_setup", [load])
    for h, v in enumerate(requests):
        j, query = v
        q = qs[query]
        earlier = None
        for num in (*SMALL, *BIG):
            names = NAMES if num in SMALL else NAMES[2:]
            lines = []
            result = {}
            for position, k in enumerate(rng.permutation(names).tolist()):
                path, r = execute(f, q, num, plan[k])
                result[k] = path
                lines.append(
                    dict(
                        dataset=key,
                        block=h,
                        stream=int(parts[j, 0]),
                        probe=query,
                        position=position,
                        **r,
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
            reference = result["full"] if "full" in result else result["line"]
            if num == SMALL[-1]:
                earlier = reference
            for line in lines:
                k = line["kind"]
                path = result[k]
                line["mismatch"] = match(reference, path)
                line["grid_miss"] = (
                    match(earlier, path.subset(num // SMALL[-1])) if num in BIG else 0
                )
                times.append(line)
            if num in BIG:
                check = verify(f, q, reference, rng)
                checks.append(
                    dict(
                        dataset=key,
                        block=h,
                        probe=query,
                        intervals=num,
                        changes=len(reference.start) - 1,
                        **check,
                    )
                )
            flush(key, times, checks)
            errors = sum(row["mismatch"] + row["grid_miss"] for row in lines)
            print(
                key,
                h,
                query,
                num,
                errors,
                *(f"{r['kind']}={r['seconds']:.3f}" for r in lines),
                flush=True,
            )
            if errors or (checks and checks[-1]["miss"]):
                raise ArithmeticError("Inspect the disagreement")
    report(key)


def report(key):
    frame = pd.read_csv(RESULTS / f"clock_compare_{key}.csv")
    info = pd.read_csv(RESULTS / f"clock_compare_{key}_setup.csv").iloc[0]
    index = pd.read_csv(RESULTS / f"clock_index_{key}.csv").iloc[0]
    fixed = info.seconds + index.total
    g = np.random.default_rng(75362)
    summary = []
    diff = []
    for n, z in frame.groupby("intervals_n"):
        ordered = z.pivot(index="block", columns="kind", values="seconds")
        count = len(ordered)
        if ordered.isna().any().any():
            raise ValueError("Missing timer")
        resample = g.integers(0, count, (5000, count))
        order = ordered.sum().sort_values()
        for tag, group in z.groupby("kind"):
            amount = group.seconds.sum()
            stats = dict(
                dataset=key,
                observations=n + 1,
                kind=tag,
                queries=count,
                cells=int(info.rows * (n + 1) * count),
                seconds=amount,
                per_query=amount / count,
                setup=fixed,
                with_index=fixed + amount,
                maxruns=group.runs.max(),
                runs=group.runs.mean(),
                bytes=group.bytes.sum(),
                mean_bytes=group.bytes.mean(),
                peak=group.peak.max(),
                errors=group.mismatch.sum(),
                fastest=order.index[0],
                penalty=amount / order.iloc[0],
            )
            for col in (
                "rank",
                "refined",
                "largest",
                "intervals",
                "splits",
                "singletons",
                "seeds",
                "scanned",
                "products",
                "anchor_bytes",
                "peak_active",
                "certified",
            ):
                stats[col] = group[col].mean() if col in group else np.nan
            summary.append(stats)
        for tag, ref in permutations(ordered.columns, 2):
            x = ordered[tag].to_numpy()
            y = ordered[ref].to_numpy()
            sa = x[resample].sum(1)
            sb = y[resample].sum(1)
            for mode, cost in (("ready", 0.0), ("all", fixed)):
                lo, hi = np.quantile((sb + cost) / (sa + cost), [0.025, 0.975])
                diff.append(
                    dict(
                        dataset=key,
                        observations=n + 1,
                        queries=count,
                        kind=tag,
                        baseline=ref,
                        billing=mode,
                        index=cost,
                        ratio=(y.sum() + cost) / (x.sum() + cost),
                        lo=lo,
                        hi=hi,
                        faster=int((y > x).sum()),
                    )
                )
    write(f"clock_summary_{key}", summary)
    write(f"clock_diff_{key}", diff)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        assert key in ("smoke", "library", "large")
        compare(key)

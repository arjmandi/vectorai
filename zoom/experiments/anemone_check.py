"""Independent enumerations and an address-scale probe, with no neural outputs."""

import csv
import tracemalloc
from collections import Counter, defaultdict
from random import Random
from time import perf_counter

from src.anemone import Class, patterns, score, signed, sweep, valid
from src.velocity_store import ROOT, check_seals


def write(tag, rows):
    with (ROOT / "results" / f"anemone_{tag}.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def lines(rng, pages):
    segments = []
    for lo, hi in pages:
        first = None
        prob = rng.random()
        for i in range(lo, hi + 1):
            keep = i < hi and rng.random() < prob
            if keep and first is None:
                first = i
            if first is not None and not keep:
                segments.append((first, i))
                first = None
    return tuple(segments)


def outcome(span, frames):
    if span is None:
        return 0
    return sum(
        1 << j for j, f in enumerate(frames) if any(a <= span[0] and b >= span[1] for a, b in f)
    )


def check_one(rng, pages, records):
    candidates = [(a, b) for lo, hi in pages for a in range(lo, hi) for b in range(a + 1, hi + 1)]
    probes = rng.sample(candidates, rng.randint(0, min(15, len(candidates))))
    nf = rng.randint(2, 10)
    frames = [lines(rng, pages) for _ in range(nf)]
    if rng.random() < 0.25:
        frames[1] = frames[0]
    weights = [1, -1] + [rng.randint(-5, 5) for _ in frames[2:]]
    items = [(a, b, w) for f, w in zip(frames, weights, strict=True) for a, b in f]
    by = defaultdict(list)
    for x in candidates + [None]:
        by[tuple(x is not None and a <= x[0] and x[1] <= b for a, b in probes)].append(x)
    records["trials"] += 1
    records["runs"] += len(items)
    records["probes"] += len(probes)
    records["frames"] += nf
    for obs, group in by.items():
        spec = Class.observe(probes, obs)
        valid(spec.hull in group and all(spec.applies(x) for x in group))
        masks = {outcome(x, frames) for x in group}
        valid(patterns(spec, frames) == masks)
        scores = [sum(w for j, w in enumerate(weights) if mask & (1 << j)) for mask in masks]
        low = min(scores)
        high = max(scores)
        independent = sum(
            min(w * int(bool(mask & (1 << j))) for mask in masks) for j, w in enumerate(weights)
        )
        ceiling = sum(
            max(w * int(bool(mask & (1 << j))) for mask in masks) for j, w in enumerate(weights)
        )
        valid(independent <= low <= high <= ceiling)
        for t, expect in ((1, low), (-1, -high)):
            data = [(a, b, t * c) for a, b, c in items]
            for fn in signed, sweep:
                v, x = fn(spec, data)
                valid(x in group and spec.applies(x) and score(data, x) == v == expect)
        records.update(
            dict(
                classes=1,
                states=len(group),
                unobserved=int(spec.hull is None),
                joint_states=len(masks),
                strict=int(high - low < ceiling - independent),
                ties=int(low == high),
                uniquely_resolved=int(low == high and independent < ceiling),
                independent=ceiling - independent,
                joint=high - low,
            )
        )


def run_small():
    rng = Random(55093)
    rows = []
    for n in [1, 2, 3, 4]:
        records = Counter()
        for _ in range(1024):
            pages = []
            start = 0
            for _ in range(n):
                end = start + rng.randint(1, 8)
                pages.append((start, end))
                start = end
            check_one(rng, pages, records)
        valid(records["strict"] and records["uniquely_resolved"])
        rows.append(dict(pages=n, **records))
        print(rows[-1], flush=True)
    write("exact", rows)


def sample_pair(rng, size):
    a = rng.randrange(size)
    return (a, rng.randrange(a + 1, size + 1))


def timed(size, k, m, planted):
    rng = Random(89420 + m + int(planted))
    center = size // 2
    probes = [sample_pair(rng, center - 1) for _ in range(k)]
    if planted:
        data = [
            (rng.randrange(center), rng.randrange(center + 1, size + 1), -rng.randint(1, 10))
            if j % 2 == 0
            else (*sample_pair(rng, center - 1), rng.randint(1, 10))
            for j in range(m)
        ]
    else:
        data = [(*sample_pair(rng, size), rng.randint(-10, 10)) for j in range(m)]

    # Construct inputs before all timings and allocation measurements.
    def prepare():
        return Class.make((0, size) if planted else None, probes)

    t0 = perf_counter()
    spec = prepare()
    t1 = perf_counter()
    best, x = sweep(spec, data)
    t2 = perf_counter()
    valid(spec.applies(x) and (x is None or 0 <= x[0] < x[1] <= size) and score(data, x) == best)
    if planted:
        valid(best == sum(min(c, 0) for a, b, c in data) == score(data, (center, center + 1)))
    simple_seconds = -1.0
    if m <= 128:
        start = perf_counter()
        v, y = signed(spec, data)
        simple_seconds = perf_counter() - start
        valid(v == best and spec.applies(y) and score(data, y) == v)
    tracemalloc.start()
    try:
        extra = prepare()
        held, peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        again = sweep(extra, data)
        active, peak_eval = tracemalloc.get_traced_memory()
        valid(again == (best, x))
    finally:
        tracemalloc.stop()
    return dict(
        words=size,
        known=int(planted),
        probes=k,
        envelope=len(spec.left),
        runs=len(data),
        minimum=best,
        left=-1 if x is None else x[0],
        right=-1 if x is None else x[1],
        prepare_s=t1 - t0,
        sweep_s=t2 - t1,
        enumerate_s=simple_seconds,
        prepare_bytes=peak,
        held_bytes=held,
        sweep_bytes=peak_eval - held,
    )


def run_large():
    results = []
    for n in [10**6, 10**12, 10**15]:
        for m in [96, 1000, 10000, 100000]:
            if n == 10**12 or m == 10000:
                for planted in [True, False]:
                    result = timed(n, 10000, m, planted)
                    print(result, flush=True)
                    results.append(result)
    write("scale", results)


if __name__ == "__main__":
    check_seals("ANEMONE-PLAN", "ANEMONE-CORE")
    run_small()
    run_large()

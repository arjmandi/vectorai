"""Audit small disagreements, then count changes on all supported costs at scale."""

import csv
import gc
import platform
import resource
import sys
from dataclasses import asdict
from time import perf_counter as clock

import numpy as np

from experiments.anchor_scale import make_law
from src.claim_anchor import Schedule, prices
from src.clause_data import RESULTS
from src.dyadic import certify
from src.native import extension

SIZES = (32, 128, 512, 2048, 16384, 131072, 1048576)
STYLES = ("fall", "near", "unit", "iid")


def local(law):
    if not np.array_equal(law.p, law.q):
        raise ValueError("Only independent marks")
    x = Schedule(*extension("dyadic_local").run(law.p, law.cost))
    if len(x.order) < len(law.p):
        x.order = np.concatenate((x.order, np.flatnonzero(law.p == 0)))
    return x


def costdiff(a, b, n):
    """Hamming differences across event costs via two range updates per item."""
    union = np.union1d(a.costs, b.costs)

    def dates(s):
        idx = np.full(n, len(union), np.int64)
        ids = np.searchsorted(union, s.costs[1:])
        idx[s.order[: s.ends[-1]]] = np.repeat(ids, np.diff(s.ends))
        return idx

    y, z = dates(a), dates(b)
    begin = np.bincount(np.minimum(y, z), minlength=len(union) + 1)
    end = np.bincount(np.maximum(y, z), minlength=len(union) + 1)
    changes = np.cumsum(begin - end)[:-1]
    return len(union), int(np.sum(changes > 0)), changes.sum(), changes.max()


def probes(a, b):
    # Test 128 selected floating switch prices with both neighboring floats,
    # and a positive grid independent of any computed prices.
    n = len(a.prob)
    rank = np.full(n, n, np.int64)
    rank[a.order] = np.arange(len(a.order))
    high = np.r_[-1, np.maximum.accumulate(rank[b.order])]
    crossings = np.asarray([], float)
    if len(b.log_price):
        locs = np.unique(np.linspace(0, len(b.log_price) - 1, 128, dtype=int))
        p = np.exp(b.log_price[locs])
        crossings = np.unique(np.concatenate([p, np.nextafter(p, 0), np.nextafter(p, 1)]))
    grid = np.geomspace(1.0, 1e-80, 193)

    def count(xs):
        unequal = 0
        for price in xs:
            r = a.ends[a.locate(float(price))]
            t = b.ends[b.locate(price)]
            unequal += int(t != r or high[t] >= t)
        return unequal

    return dict(
        boundary=len(crossings), unequal=count(crossings), grid=len(grid), grid_diff=count(grid)
    )


def compact(s, cap):
    if hasattr(s, "shown"):
        return s.shown[np.searchsorted(s.costs, cap, "right") - 1]
    return np.stack([s.at(j) for j in np.searchsorted(s.costs, cap, "right") - 1])


def small(a, b, cheap, law):
    start = clock()
    old = law.prices()
    seconds = clock() - start
    caps = np.union1d(b.costs, old.costs)
    key, known, other = map(lambda h: compact(h, caps), (a, b, old))
    unequal = (known != other).any(1)
    y = (known == key).all(1)
    z = (other == key).all(1)
    scores = dict(
        reference_s=seconds,
        costs=len(caps),
        conflicts=unequal.sum(),
        compiled=(unequal & y).sum(),
        reference=(unequal & z).sum(),
        neither=(unequal & ~(y | z)).sum(),
        both_wrong=(~unequal & ~y).sum(),
    )
    all_costs = np.union1d(caps, np.union1d(a.costs, cheap.costs))
    baseline = compact(a, all_costs)
    scores["full_costs"] = len(all_costs)
    for k, s in (("slow", old), ("current", b), ("local", cheap)):
        err = baseline != compact(s, all_costs)
        scores[k + "_different"] = err.any(1).sum()
        scores[k + "_bits"] = err.sum()
    return scores


def one(n, style):
    law = make_law(n, style)
    if not np.array_equal(law.p, law.q):
        raise ValueError("A dependent law cannot enter this study")
    start = clock()
    a = certify(law.p, law.cost)
    elapsed = clock() - start
    first = dict(n=n, style=style)
    timers, methods = {}, {}
    for k, fn in [("prior", lambda v: prices(v)[0]), ("local", local)]:
        loops = []
        for _ in range(3):
            start = clock()
            h = fn(law)
            t = clock() - start
            loops.append(t)
        timers[k] = float(np.median(loops))
        methods[k] = h
    rows = []
    for k, s in methods.items():
        costs, diff, bits, peak = costdiff(a, s, n)
        rank_diff = np.sum(a.order != s.order)
        price_stats = probes(a, s)
        rows.append(
            dict(
                **first,
                method=k,
                certified=len(a.ends),
                displayed=len(s.ends),
                costs=costs,
                different=diff,
                bits=bits,
                largest=peak,
                displaced=rank_diff,
                seconds=timers[k],
                **price_stats,
            )
        )
    prior, cheap = methods.values()
    test = small(a, prior, cheap, law) if n <= 512 or (n <= 2048 and style == "unit") else None
    if test is not None:
        assert costdiff(a, prior, n)[1] <= test["current_different"]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        peak *= 1024
    stats = dict(
        **first, views=len(a.ends), width=a.shift, time=elapsed, peak_so_far=peak, **asdict(a.work)
    )
    return stats, rows, (dict(**first, **test) if test is not None else None)


def run(mode):
    if mode not in ("pilot", "test"):
        raise ValueError("pilot or test")
    # Compile before any timing.
    prices(make_law(16, "unit"))
    local(make_law(16, "unit"))
    files = {}
    try:
        for n in SIZES[:3] if mode == "pilot" else SIZES:
            for style in STYLES:
                gc.collect()
                stats, rows, audit = one(n, style)
                data = dict(work=[stats], compare=rows, small=[audit] if audit is not None else [])
                for name, values in data.items():
                    if name not in files:
                        f = (RESULTS / f"dyadic_{name}_{mode}.csv").open("w", newline="")
                        w = csv.DictWriter(f, fieldnames=values[0].keys())
                        files[name] = (f, w)
                        w.writeheader()
                    f, w = files[name]
                    w.writerows(values)
                    f.flush()
                print(
                    n,
                    style,
                    stats["views"],
                    round(stats["time"], 4),
                    [t["different"] for t in rows],
                    flush=True,
                )
    finally:
        for f, _ in files.values():
            f.close()


if __name__ == "__main__":
    run(*sys.argv[1:])

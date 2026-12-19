"""Independent subset and nested-path checks for the signed cumulative control."""

import csv
from collections import Counter

import numpy as np

from src.azalea_path import couple, grid
from src.gardenia_signed import Signed
from src.guten import check
from src.velocity_store import ROOT, check_seals


def simulate(rng, n, do_paths):
    lengths = rng.integers(1, 9, n)
    # Force every breakpoint to be present in the input, even when weights cancel.
    span = np.array(
        [(i, i + 1) for i in range(n)]
        + [tuple(sorted(rng.choice(n + 1, 2, replace=False))) for _ in range(2 * n)]
    )
    money = rng.integers(-18, 20, len(span))
    ptr = np.r_[0, lengths.cumsum()]
    f = Signed.make(ptr[span], money)
    check(np.array_equal(f.edges, span) and np.array_equal(f.length, lengths))
    masks = np.arange(1 << n)[:, None] >> np.arange(n) & 1
    active = masks.astype(bool)
    credit = np.column_stack([active[:, a:b].all(1) for a, b in span]) @ money
    prices = masks @ lengths
    keep = rng.random(n) < 0.25
    use = (rng.random(n) < 0.7) | keep
    lo = int(keep @ lengths)
    cap = np.arange(lo, int(lengths.sum()) + 1)
    valid = active[:, keep].all(1) & (~active[:, ~use]).all(1)
    result = f.solve(cap, required=keep, allowed=use)
    best = np.full(ptr[-1] + 1, -(10**6))
    np.maximum.at(best, prices[valid], credit[valid])
    trace = np.maximum.accumulate(best)
    check(np.array_equal(trace[cap], result.gain))
    check(np.array_equal(np.searchsorted(trace, result.gain), result.spent))
    pos = np.abs(money)
    news = Signed.make(ptr[span], pos).solve(cap)
    earlier = grid(ptr[-1], ptr[span], pos).solve(cap)
    check(np.array_equal(earlier.gain, news.gain) and np.array_equal(earlier.spent, news.spent))
    row = dict(
        trials=1,
        caps=len(cap),
        negative=int((result.gain < 0).sum()),
        compared=len(cap),
        paths=int(do_paths),
        improved=0,
        separated=0,
        expanded=0,
        interrupted=0,
    )
    if do_paths:
        limits = np.sort(rng.choice(ptr[-1] + 1, 3, replace=False))
        plan = couple(f, limits, limit=100000)
        # Exact max over all subsets of each mask for the previous layer.
        dp = np.zeros(len(active), dtype="i8")
        for t in limits:
            dp = np.where(prices <= t, dp + credit, -(10**6))
            for bit in range(n):
                y = dp.reshape(-1, 2, 1 << bit)
                np.maximum(y[:, 1], y[:, 0], out=y[:, 1])
        final = int(dp.max())
        check(plan.lower == plan.upper == final)
        early = couple(f, limits, limit=0)
        check(early.lower <= final <= early.upper)
        row.update(
            improved=int(plan.lower > early.lower),
            separated=int(final < plan.choices["independent"].value),
            expanded=plan.expanded,
            interrupted=int(early.lower < early.upper),
        )
    return row


if __name__ == "__main__":
    check_seals("GARDENIA-SIGNED-PLAN", "GARDENIA-SIGNED-CODE", "AZALEA-PATH-CODE", "BIND-CORE")
    rng = np.random.default_rng(550123)
    records = []
    for n in range(2, 13):
        v = Counter()
        for i in range(256):
            v.update(simulate(rng, n, i < 128))
        records.append(dict(cells=n, **v))
        print(records[-1], flush=True)
    with (ROOT / "results/gardenia_signed.csv").open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)

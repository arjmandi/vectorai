"""Independent, interleaved calls for all-price guarantees conditional on inputs.

The fixed comparators get the held-out residuals to choose their number of updates.
No segmentation, reference answer, known winner or early iteration state is reused.
"""

import argparse
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.passage_paths import Paths, solve
from src.path_certificate import check

from .common import write
from .hop_data import titles
from .path_envelope import KINDS, MAIN, inputs

ARMS = ("raw", "once", "fixed", "best_seen", "one_then_fixed", "doubling", "adaptive")


def choose_horizon(series, tolerance):
    if not (np.isfinite(series).all() and series.ndim == 2 and len(series)):
        raise ValueError("Check proof data")
    single = np.flatnonzero(series.max(0) <= tolerance)
    if not len(single):
        raise ValueError("A longer fixed comparison is needed")
    seen = (series <= tolerance).argmax(1)
    return int(single[0]), int(seen.max())


def schedule(arm, single, anytime):
    if arm == "raw":
        return -1, frozenset(), False
    if arm == "once":
        return 1, frozenset([1]), False
    if arm == "fixed":
        return single, frozenset([single]), False
    if arm == "best_seen":
        return anytime, frozenset(range(anytime + 1)), False
    if arm == "one_then_fixed":
        return single, frozenset([min(1, single), single]), True
    if arm == "doubling":
        return single, frozenset([single, *[2**i for i in range(single.bit_length())]]), True
    if arm == "adaptive":
        return single, frozenset(range(single + 1)), True
    raise ValueError(arm)


def run_one(p, v, q, c, policy, tol=MAIN):
    last, checkpoints, early = policy
    law = Paths(p, v, q)
    if last < 0:
        order = np.argsort(-(law.share / c), kind="stable")
        return 0, -1.0, int(order[0]), len(order)
    best = None
    for s in solve(law, c, steps=last):
        if s.round in checkpoints:
            proof = check(s, c)
            if best is None or proof.maximum < best.maximum:
                best = proof
            if early and best.maximum <= tol:
                break
    if s.round not in checkpoints:
        proof = check(s, c)
        if best is None or proof.maximum < best.maximum:
            best = proof
    return s.round, best.maximum, int(best.order[0]), len(best.rates)


def timing(part, limit):
    with np.load(RESULTS / f"envelope_{part}_{limit}.npz") as f:
        gap = f["pooled"]
    heads = {kind: choose_horizon(series, MAIN) for kind, series in zip(KINDS, gap, strict=True)}
    print(heads, flush=True)
    records = []
    rng = np.random.default_rng(202612)
    run_one(
        np.array([0.3, 0.7]), np.ones((2, 8)), np.full(4, 0.25), np.ones(2), schedule("fixed", 3, 2)
    )
    loc = 0
    for j in titles(part):
        p, v, q, cost = inputs(j)
        n = len(p)
        start = time.perf_counter()
        for begin in range(0, n, 12):
            sl = slice(begin, min(begin + 12, n))
            ordered = [(i, k) for i in KINDS for k in ARMS]
            rng.shuffle(ordered)
            for run, (kind, arm) in enumerate(ordered):
                cases = list(zip(p[sl], v[sl], q[sl], cost[kind][sl], strict=True))
                policy = schedule(arm, *heads[kind])
                t = time.perf_counter()
                result = [run_one(a, b, d, c, policy) for a, b, d, c in cases]
                elapsed = time.perf_counter() - t
                steps, errors, top, blocks = map(np.asarray, zip(*result, strict=True))
                if arm in ("fixed", "once", "adaptive", "best_seen"):
                    after = gap[KINDS.index(kind), loc + begin : loc + sl.stop]
                    if arm == "adaptive":
                        expected = after[np.arange(len(after)), (after <= MAIN).argmax(1)]
                    elif arm == "best_seen":
                        expected = after[:, : policy[0] + 1].min(1)
                    else:
                        expected = after[:, policy[0]]
                    np.testing.assert_allclose(errors, expected, rtol=0.0, atol=2e-10)
                if arm not in ("raw", "once") and not np.all(errors <= MAIN):
                    raise AssertionError("Missing simultaneous guarantee")
                records.append(
                    dict(
                        book=j,
                        start=begin,
                        n=len(errors),
                        slot=run,
                        unit=kind,
                        method=arm,
                        fixed=heads[kind][0],
                        anytime=heads[kind][1],
                        seconds=elapsed,
                        updates=steps.sum(),
                        max_steps=steps.max(),
                        uncertified=int(np.count_nonzero((errors > MAIN) | (errors < 0))),
                        worst=float(errors.max()) if arm != "raw" else None,
                        blocks=blocks.sum(),
                        checksum=top.sum(),
                    )
                )
        loc += n
        print(j, n, round(time.perf_counter() - start, 2), flush=True)
    if loc != gap.shape[1]:
        raise ValueError("Incomplete panel")
    return records


def aggregate(records, part):
    frame = pd.DataFrame(records)
    rows = []
    diff = []
    for unit in KINDS:
        a = frame[frame.unit == unit]
        block = a.groupby(["book", "method"]).seconds.sum().unstack()
        # Two labels use overlapping source text. Preserve both in one draw.
        cluster = block.groupby([35 if k == 37 else k for k in block.index]).sum()
        idx = np.random.default_rng(138).integers(len(cluster), size=(5000, len(cluster)))
        for method in ARMS:
            hit = a[a.method == method]
            sec = hit.seconds.sum()
            n = hit.n.sum()
            rows.append(
                dict(
                    unit=unit,
                    method=method,
                    n=n,
                    seconds=sec,
                    ms=sec * 1000 / n,
                    steps=hit.updates.sum() / n,
                    largest=hit.max_steps.max(),
                    miss=hit.uncertified.sum(),
                    worst=hit.worst.max() if method != "raw" else None,
                    blocks=hit.blocks.sum() / n,
                    fixed=hit.fixed.iloc[0],
                    anytime=hit.anytime.iloc[0],
                )
            )
            if method != "adaptive":
                ratio = cluster[method].to_numpy()[idx].sum(1) / cluster.adaptive.to_numpy()[
                    idx
                ].sum(1)
                lo, hi = np.quantile(ratio, [0.025, 0.975])
                diff.append(
                    dict(unit=unit, control=method, ratio=sec / block.adaptive.sum(), lo=lo, hi=hi)
                )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    tag = "path_clock_" + part
    write(tag, rows)
    write(tag + "_diff", diff)
    write(tag + "_blocks", records)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=["val", "test"])
    a.add_argument("--limit", type=int, default=24)
    opt = a.parse_args()
    aggregate(timing(opt.part, opt.limit), opt.part)

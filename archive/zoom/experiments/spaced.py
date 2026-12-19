"""Charge the complete service for eight distinct passages, including the text returned."""

import argparse
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.wordfield import SPACED, Library, engine

from .common import bootstrap, write
from .indexed import memory
from .volumes import coverage, init


def run(count, block):
    rows, source, prompts, target, _ = init(count)
    machine = engine()
    t0 = time.perf_counter()
    library = Library(source, machine)
    base = time.perf_counter() - t0
    name = "spaced" if count == 10000 else f"spaced_pilot{count}"
    print("built", round(base, 3), flush=True)
    write(
        name + "_phases",
        [
            dict(
                n=count, books=len(source), sentences=library.bounds[-1], rss=memory(), seconds=base
            )
        ],
    )
    rng = np.random.default_rng(763)
    loc = {k: [] for k in SPACED}
    data = {k: [] for k in SPACED}
    scores = {k: [] for k in SPACED}
    times = []
    for op in SPACED:
        library.search([("A warm up request about breakfast.", "Another point of view.")], mode=op)
    for begin in range(0, count, block):
        part = prompts[begin : begin + block]
        for slot, op in enumerate(rng.permutation(SPACED)):
            t1 = time.perf_counter_ns()
            candidates, idx, z, work = library.search(part, mode=op)
            secs = (time.perf_counter_ns() - t1) * 1.0e-9
            assert np.isfinite(z).all() and (z >= 0).all()
            times.append(dict(block=begin, slot=slot, method=op, n=len(part), seconds=secs))
            loc[op].append(idx)
            scores[op].append(z)
            used = 5 + np.minimum(5, np.diff(np.sort(idx, axis=1), axis=1)).sum(1)
            if op != "overlap":
                assert (used == 40).all()
            for j, ex in enumerate(candidates):
                data[op].append((*work[j], *coverage(ex, target[begin + j]), used[j]))
        if begin % 512 == 0:
            print("processed", begin + len(part), time.perf_counter() - t0, flush=True)
    blocks = pd.DataFrame(times).pivot(index="block", columns="method", values="seconds")
    loc = {k: np.concatenate(v) for k, v in loc.items()}
    scores = {k: np.concatenate(v) for k, v in scores.items()}
    data = {k: np.asarray(v, dtype="d") for k, v in data.items()}
    refs = loc["full_dp"]
    optimal = scores["full_dp"].sum(1)
    summary = []
    diffs = []
    group = np.array([v[0] for v in target])
    draw = rng.integers(len(blocks), size=(4000, len(blocks)))
    for op in SPACED:
        change = (np.sort(loc[op], axis=1) != np.sort(refs, axis=1)).any(1)
        order = (loc[op] != refs).any(1)
        loss = optimal - scores[op].sum(1)
        a = blocks[op].to_numpy()
        rec = dict(
            method=op,
            n=count,
            setup_s=base,
            service_s=a.sum(),
            total_s=base + a.sum(),
            ms=a.sum() * 1000 / count,
            different=change.sum(),
            reordered=order.sum(),
            lower=(loss > 1.0e-7).sum(),
            max_loss=loss.max(),
            value=scores[op].sum(1).mean(),
            **dict(
                zip(
                    [
                        "events",
                        "visits",
                        "exposed",
                        "passes",
                        "book1",
                        "book8",
                        "full1",
                        "full8",
                        "words",
                        "unique",
                    ],
                    data[op].mean(0),
                    strict=True,
                )
            ),
        )
        summary.append(rec)
        print(
            op,
            int(change.sum()),
            round(rec["total_s"], 3),
            "coverage",
            rec["full8"],
            "unique",
            round(rec["unique"], 3),
            flush=True,
        )
        for ref in SPACED:
            if op == ref:
                continue
            b = blocks[ref].to_numpy()
            delta, low, high = bootstrap(data[op][:, 7] - data[ref][:, 7], group)
            for phase, t in [("service", 0.0), ("total", base)]:
                lo, hi = np.quantile((b[draw].sum(1) + t) / (a[draw].sum(1) + t), [0.025, 0.975])
                diffs.append(
                    dict(
                        method=op,
                        baseline=ref,
                        phase=phase,
                        ratio=(b.sum() + t) / (a.sum() + t),
                        lo=lo,
                        hi=hi,
                        coverage_delta=delta,
                        coverage_lo=low,
                        coverage_hi=high,
                    )
                )
    write(name + "_blocks", times)
    write(name + "_ratios", diffs)
    write(name, summary)
    np.savez_compressed(
        RESULTS / (name + ".npz"), rows=rows, **loc, **{k + "_data": v for k, v in data.items()}
    )
    for op in SPACED:
        if op in ("overlap", "greedy_dp"):
            continue
        np.testing.assert_allclose(scores[op].sum(1), optimal, rtol=5.0e-13, atol=1.0e-12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=64)
    args = p.parse_args()
    run(args.n, args.block)

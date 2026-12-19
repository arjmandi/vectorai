"""Fresh retrieval with an interval-valued posterior over 64 field peaks in 51 books."""

import argparse
import time

import numpy as np
import pandas as pd

from src.coverage import OFFSETS, choose, kernel
from src.data import OUT, RESULTS
from src.wordfield import Library, engine, prepare

from .common import bootstrap, write
from .volumes import init


def plan(centers, strength, edges, mode, frequencies):
    if mode == "overlap":
        return centers[:, :8]
    given = mode.split("_")
    code, powr = given[0], float(given[1])
    algorithm = "bounded" if len(given) == 2 else given[2]
    off, length = OFFSETS.T
    valid = (off <= 2) & (off + length > 2) if code == "inside" else np.ones(15, dtype=bool)
    ratios = (
        valid * frequencies[length - 1] / np.bincount(length, weights=valid.astype(float))[length]
    )
    probability = np.maximum(strength, 1.0e-20) ** powr
    mass = (probability / probability.sum(1, keepdims=True))[:, :, None] * ratios
    tag = np.searchsorted(edges[1:], centers, side="right")
    idx, _, _ = choose(centers, edges[tag + 1], mass, (8,), algorithm, start=edges[tag])
    return idx[:, 0]


def run(n, block):
    rows, src, q, gold, _ = init(n)
    tags = [
        "overlap",
        "inside_2",
        "uniform_1",
        "uniform_2",
        "uniform_4",
        "uniform_2_greedy",
        "uniform_2_individual",
        "uniform_2_all",
    ]
    mdl = engine()
    kernel()
    freqs = np.load(OUT / "interval_prior.npy")
    now = time.perf_counter()
    lib = Library(src, mdl)
    built = time.perf_counter() - now
    name = "shelf" if n == 10000 else f"shelf_{n}"
    y = np.array([(lib.bounds[lib.names.index(t)] + s, m) for t, s, m in gold])
    print("ready", n, round(built, 2), flush=True)
    loc = {k: [] for k in tags}
    data = {k: [] for k in tags}
    times = []
    rng = np.random.default_rng(3491)
    for begin in range(0, n, block):
        part = q[begin : begin + block]
        start = time.perf_counter_ns()
        ids, z, cost = lib.table.peaks([prepare(*a) for a in part])
        common = (time.perf_counter_ns() - start) * 1.0e-9
        target = y[begin : begin + block]
        for slot, op in enumerate(rng.permutation(tags)):
            t0 = time.perf_counter_ns()
            choice = plan(ids, z, lib.bounds, op, freqs)
            books = np.searchsorted(lib.bounds[1:], choice, side="right")
            first = choice - lib.bounds[books] - 2
            result = [
                [" ".join(lib.texts[lib.names[j]][s : s + 5]) for j, s in zip(b, a, strict=True)]
                for b, a in zip(books, first, strict=True)
            ]
            took = (time.perf_counter_ns() - t0) * 1.0e-9
            times.append(
                dict(
                    block=begin,
                    slot=slot,
                    n=len(part),
                    method=op,
                    common=common,
                    selection_and_text=took,
                    seconds=common + took,
                )
            )
            hit = ((choice - 2 <= target[:, :1]) & (target.sum(1)[:, None] <= choice + 3)).any(1)
            unique = 5 + np.minimum(5, np.diff(np.sort(choice, 1), axis=1)).sum(1)
            words = np.array([sum(len(t.split()) for t in labels) for labels in result])
            data[op].append(np.column_stack([hit, unique, words]))
            loc[op].append(choice)
        if begin % 2048 == 0:
            print("processed", begin + len(part), time.perf_counter() - now, flush=True)
    loc = {k: np.concatenate(v) for k, v in loc.items()}
    z = {k: np.concatenate(v).astype("d") for k, v in data.items()}
    clocks = pd.DataFrame(times).groupby("method").sum(numeric_only=True)
    summary = []
    diff = []
    groups = [t[0] for t in gold]
    if n == 10000:
        prior = np.load(RESULTS / "spaced.npz")
        assert np.array_equal(loc["overlap"], prior["overlap"])
        z["disjoint"] = prior["until_dp_data"][:, [7, 9, 8]]
    for op in tags:
        rec = dict(
            method=op,
            n=n,
            setup_s=built,
            search_s=clocks.common[op],
            post_s=clocks.selection_and_text[op],
            total_s=clocks.seconds[op] + built,
            full=z[op][:, 0].mean(),
            distinct=z[op][:, 1].mean(),
            words=z[op][:, 2].mean(),
        )
        summary.append(rec)
        print(
            op,
            round(rec["full"], 5),
            round(rec["distinct"], 2),
            round(rec["total_s"], 3),
            flush=True,
        )
        for ref in z:
            if op == ref:
                continue
            change = z[op][:, 0] - z[ref][:, 0]
            d, lo, hi = bootstrap(change, groups)
            diff.append(
                dict(
                    method=op,
                    baseline=ref,
                    delta=d,
                    lo=lo,
                    hi=hi,
                    wins=(change > 0).sum(),
                    losses=(change < 0).sum(),
                )
            )
    assert np.array_equal(loc["uniform_2_all"], loc["uniform_2"])
    write(name, summary)
    write(name + "_diff", diff)
    write(name + "_blocks", times)
    np.savez_compressed(
        RESULTS / (name + ".npz"), rows=rows, **loc, **{op + "_quality": v for op, v in z.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=64)
    args = p.parse_args()
    run(args.n, args.block)

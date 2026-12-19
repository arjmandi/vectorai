"""Measure multi-volume selection including bounds, index and text extraction."""

import argparse
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.wordfield import Library, engine

from .common import write
from .indexed import memory
from .relic_data import books, gold, questions

AUGMENTED = ("unpruned", "certified", "first", "three")
ORDINARY = ("radius", "adaptive", "lexical")


def init(count):
    inv = pd.read_csv(RESULTS / "relic_inventory.csv")
    inv = inv[inv.tag == "extra"]
    names = books()
    prompts = questions()
    labels = gold()
    titles = sorted(inv.book.unique())
    rows = inv.row.to_numpy()[:count]
    assert len(rows) == count and len(titles) == 51
    dense = np.load(RESULTS / "indexed_10k.npz")
    assert np.array_equal(rows, dense["rows"][:count])
    source = {t: names[t] for t in titles}
    query = [(prompts[i]["before"], prompts[i]["after"]) for i in rows]
    target = [(prompts[i]["novel"], labels[i]["start"], labels[i]["length"]) for i in rows]
    return rows, source, query, target, dense["dense"][:count]


def coverage(view, label):
    name, lo, width = label
    titles = np.fromiter((c.book == name for c in view), bool)
    full = titles & np.fromiter((c.first <= lo and lo + width <= c.stop for c in view), bool)
    return (titles[0], titles.any(), full[0], full.any(), sum(len(c.quote.split()) for c in view))


def measure(library, modes, query, target, block=64):
    rng = np.random.default_rng(692571)
    predictions = {op: [] for op in modes}
    metrics = {op: [] for op in modes}
    costs = []
    for op in modes:
        library.search([("A warm up request about breakfast.", "Another point of view.")], mode=op)
    for begin in range(0, len(query), block):
        part = query[begin : begin + block]
        for slot, op in enumerate(rng.permutation(modes)):
            t0 = time.perf_counter_ns()
            excerpts, pos, scores, work = library.search(part, k=8, width=5, mode=op)
            secs = (time.perf_counter_ns() - t0) * 1.0e-9
            assert np.all(np.isfinite(scores)) and np.all(work[:, 3] == 0)
            predictions[op].append(pos)
            costs.append(dict(block=begin, slot=slot, method=op, n=len(part), seconds=secs))
            for i, (ex, cost) in enumerate(zip(excerpts, work, strict=True)):
                metrics[op].append((*cost, *coverage(ex, target[begin + i])))
        if begin % 1024 == 0:
            print("processed", begin + len(part), flush=True)
    return (
        pd.DataFrame(costs),
        {k: np.concatenate(v) for k, v in predictions.items()},
        {k: np.asarray(v, float) for k, v in metrics.items()},
    )


def report(name, rows, ref, timing, locations, metrics, costs, focus):
    summary, ratios = [], []
    blocks = timing.pivot(index="block", columns="method", values="seconds")
    rng = np.random.default_rng(7582)
    cases = rng.integers(len(blocks), size=(4000, len(blocks)))
    for op, setup in costs.items():
        total = blocks[op].sum()
        change = (locations[op] != ref).any(axis=1)
        vals = metrics[op]
        rec = dict(
            method=op,
            n=len(rows),
            different=change.sum(),
            seconds=total,
            setup_s=setup,
            total_s=setup + total,
            ms=1000 * total / len(rows),
            **dict(
                zip(
                    [
                        "events",
                        "visits",
                        "opened",
                        "violations",
                        "book1",
                        "book8",
                        "full1",
                        "full8",
                        "words",
                    ],
                    vals.mean(0),
                    strict=True,
                )
            ),
        )
        summary.append(rec)
        print(
            op,
            int(change.sum()),
            "total",
            round(rec["total_s"], 3),
            "opened",
            round(rec["opened"], 3),
            "coverage",
            rec["full8"],
            flush=True,
        )
        for candidate in focus:
            if op == candidate:
                continue
            a = blocks[op].values
            b = blocks[candidate].values
            ax = a[cases].sum(1)
            bx = b[cases].sum(1)
            for phase in ("total", "service"):
                dx = setup if phase == "total" else 0
                dy = costs[candidate] if phase == "total" else 0
                lo, hi = np.quantile((ax + dx) / (bx + dy), [0.025, 0.975])
                ratios.append(
                    dict(
                        method=candidate,
                        control=op,
                        cost=phase,
                        ratio=(a.sum() + dx) / (b.sum() + dy),
                        lo=lo,
                        hi=hi,
                    )
                )
    write(name + "_blocks", timing.to_dict("records"))
    write(name + "_ratios", ratios)
    write(name, summary)
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        rows=rows,
        **locations,
        **{k + "_metrics": v for k, v in metrics.items()},
    )


def run(count, block):
    rows, source, prompts, target, dense = init(count)
    machine = engine()
    t0 = time.perf_counter()
    library = Library(source, machine)
    base = time.perf_counter() - t0
    before = memory()
    t0 = time.perf_counter()
    library.table.write_bounds()
    extra = time.perf_counter() - t0
    info = dict(
        setup_s=base,
        extra_s=extra,
        highwater_base=before,
        highwater_extended=memory(),
        extra_bytes=library.table.extra_bytes,
        books=len(source),
        sentences=library.bounds[-1],
        grams=library.table.terms,
    )
    print(info, flush=True)
    name = "volumes" if count == 10000 else f"volumes_pilot{count}"
    write(name + "_phases", [info])
    costs = {k: base + (extra if k in AUGMENTED else 0) for k in (*ORDINARY, *AUGMENTED)}
    timing, loc, data = measure(library, list(costs), prompts, target, block)
    report(name, rows, dense, timing, loc, data, costs, ["certified", "three"])
    for op in ("unpruned", "certified", "adaptive", "radius"):
        assert np.array_equal(loc[op], dense), op


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--block", type=int, default=64)
    args = p.parse_args()
    run(args.n, args.block)

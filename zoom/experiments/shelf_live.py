"""Model loading, collection build and uncached access to actual quotation strings."""

import sys
import time

import numpy as np
import pandas as pd

from src.collection import Collection, Reader, attributes
from src.coverage import kernel
from src.data import RESULTS
from src.wordfield import Library, engine

from .common import bootstrap, write
from .coverage_data import corpus
from .extend import display

MODES = ("overlap", "fixed", "greedy", "batch", "nested", "price")


def serve(split, block=64):
    source, requests, group, keys, begin, length, edge = corpus(split)
    assert len(set(keys)) == len(keys)
    n = len(requests)
    target = attributes(source)[:, 0].astype(int).clip(1)
    filename = "shelf_live_" + split
    compiler = engine()
    kernel()
    start = time.perf_counter()
    model = Reader()
    load = time.perf_counter() - start
    groups = []
    times = []
    single = []
    selected = {k: np.full((n, 16), -1, "i") for k in MODES}
    tags = {u: j for j, u in enumerate(source)}
    rng = np.random.default_rng(481540)
    clock = time.perf_counter()
    for part in range(0, len(source), 17):
        names = list(source)[part : part + 17]
        documents = {t: source[t] for t in names}
        # Pool membership routes the test harness to the collection only.
        idx = np.flatnonzero(np.isin(group, names))
        now = time.perf_counter()
        library = Library(documents, compiler)
        base = time.perf_counter() - now
        service = Collection.__new__(Collection)
        service.lib = library
        service.reader = model
        now = time.perf_counter()
        service.attrs = attributes(documents)
        extra = time.perf_counter() - now
        groups.append(
            dict(part=part, books=len(names), rows=len(idx), core=base, attrs=extra, load=load)
        )
        warm = [("The clerk noticed the train", "on the morning of the trip.")]
        service.search(warm, mode="price")
        library.search(warm, mode="overlap")
        print(split, "ready", part, len(idx), round(base + extra, 2), flush=True)
        for low in range(0, len(idx), block):
            use = idx[low : low + block]
            q = [requests[t] for t in use]
            for slot, op in enumerate(rng.permutation(MODES)):
                start = time.perf_counter_ns()
                if op == "overlap":
                    res, addr, z, work = library.search(q, mode="overlap")
                else:
                    res, work = service.search(q, mode=op)
                elapsed = (time.perf_counter_ns() - start) * 1.0e-9
                total = sum(map(len, res))
                times.append(
                    dict(
                        part=part,
                        row=low,
                        n=len(q),
                        method=op,
                        slot=slot,
                        seconds=elapsed,
                        opened=total,
                        visited=work[:, 1].sum(),
                    )
                )
                if op != "price":
                    assert total == len(q) * 8
                for r, seq in zip(use, res, strict=True):
                    for j, v in enumerate(seq):
                        a = v.first if op == "overlap" else v.start
                        s = v.quote if op == "overlap" else v.text
                        assert v.stop - a == 5 and " ".join(source[v.book][a : v.stop]) == s
                        selected[op][r, j] = edge[tags[v.book]] + a + 2
            if low % 1024 == 0:
                print(part, low, round(time.perf_counter() - clock, 2), flush=True)
        for r in idx[:96]:
            for op in rng.permutation(["price", "fixed", "overlap"]):
                start = time.perf_counter_ns()
                if op == "overlap":
                    ex = library.search([requests[r]], mode=op)[0][0]
                else:
                    ex = service.search([requests[r]], mode=op)[0][0]
                ms = (time.perf_counter_ns() - start) * 1.0e-6
                rec = [
                    edge[tags[v.book]] + (v.first if op == "overlap" else v.start) + 2 for v in ex
                ]
                assert (
                    np.array_equal(rec, selected[op][r, : len(rec)])
                    and len(rec) == (selected[op][r] >= 0).sum()
                )
                single.append(dict(part=part, row=r, method=op, depth=len(rec), ms=ms))
        del service, library
    write(filename + "_setup", groups)
    write(filename + "_blocks", times)
    write(filename + "_singleton", single)
    np.savez_compressed(RESULTS / (filename + ".npz"), **selected)
    scores = {}
    with np.load(RESULTS / f"claims_{split}.npz") as f:
        control = {
            "fixed": f["bounded"],
            "batch": f["bounded"],
            "price": f["greedy"],
            "greedy": f["greedy"],
            "nested": f["greedy"],
        }
    setup = {
        op: sum(q["core"] for q in groups)
        + (0.0 if op == "overlap" else load + sum(q["attrs"] for q in groups))
        for op in MODES
    }
    panels = pd.DataFrame(times).pivot(index=["part", "row"], columns="method", values="seconds")
    results = []
    diff = []
    draw = rng.integers(len(panels), size=(4000, len(panels)))
    for op, x in selected.items():
        widths = (x >= 0).sum(1)
        assert np.all(widths > 0)
        different = (
            int(np.sum((control[op][np.arange(n), widths - 1] != x).any(1)))
            if op in control
            else -1
        )
        val = display(x, widths, target, begin, length)
        scores[op] = val
        seconds = panels[op].sum()
        bench = [a["ms"] for a in single if a["method"] == op]
        p50, p95 = np.quantile(bench, [0.5, 0.95]) if bench else (np.nan, np.nan)
        rec = dict(
            method=op,
            n=n,
            books=len(source),
            collections=len(groups),
            setup_s=setup[op],
            service_s=seconds,
            total_s=setup[op] + seconds,
            us=seconds * 1.0e6 / n,
            p50_ms=p50,
            p95_ms=p95,
            different=different,
            **{k: v.mean() for k, v in val.items()},
        )
        print(
            split,
            op,
            round(rec["full"], 5),
            round(rec["windows"], 3),
            round(rec["total_s"], 3),
            different,
            flush=True,
        )
        results.append(rec)
        assert different <= 0
    for op in MODES:
        for ref in MODES:
            if op == ref:
                continue
            u, v = panels[op].values, panels[ref].values
            a, b = setup[op], setup[ref]
            lo, hi = np.quantile((v[draw].sum(1) + b) / (u[draw].sum(1) + a), [0.025, 0.975])
            delta, left, right = bootstrap(scores[op]["full"] - scores[ref]["full"], group)
            diff.append(
                dict(
                    method=op,
                    baseline=ref,
                    ratio=(v.sum() + b) / (u.sum() + a),
                    lo=lo,
                    hi=hi,
                    delta=delta,
                    delta_lo=left,
                    delta_hi=right,
                )
            )
    write(filename, results)
    write(filename + "_diff", diff)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("trial", "hold")
        serve(job)

"""Fresh CPU kernels on fixed term IDs for both lengths of the same book queries."""

import argparse
import time

import numpy as np
import pandas as pd

from src.threshold import ImpactIndex, certify
from src.threshold_kernel import kernel

from .common import write
from .normalization import book_set

MODES = [
    ("full", 1),
    ("raw", 32),
    ("sorted", 32),
    ("bucket", 32),
    ("heap", 1),
    ("heap", 32),
    ("heap", 128),
]


def measure(split, trim, rounds, repeats):
    kernel()
    rng = np.random.default_rng(59135)
    reports = []
    raw = []
    bits = []
    t0 = time.perf_counter()
    for bid, z, w in book_set(split, trim):
        t1 = time.perf_counter()
        a = w.weight("lift")
        dev = np.sqrt(np.bincount(w.d.doc, weights=a**2 * w.q * (1 - w.q)))
        v = a / dev[w.d.doc]
        coefficients = z.d.records(v)
        float_scores = (z.queries["log"] @ coefficients.T).toarray()
        best = float_scores == float_scores.max(1, keepdims=True)
        for precision in [4, 8, 12, 24, 16]:
            idx = ImpactIndex.from_csr(coefficients, precision)
            inputs = idx.inputs(z.q)
            native = idx.native()
            actual, work = native.run(*inputs, "full")
            top = actual[np.arange(len(actual)), z.correct] / actual.sum(1)
            bits.append(
                dict(
                    book=bid,
                    n=len(actual),
                    precision=precision,
                    changed=np.any(actual != best, axis=1).sum(),
                    top=z.weights @ top,
                    keys=len(idx.ptr) - 1,
                    postings=len(idx.doc),
                    queries=len(inputs[1]),
                )
            )
        exact = idx.accumulate(inputs)
        assert np.array_equal(exact == exact.max(1, keepdims=True), actual)
        for i in [0, len(z.correct) - 1]:
            masked, track = certify(w.n, idx.columns(inputs, i))
            assert np.array_equal(masked, np.flatnonzero(actual[i]))
        t2 = time.perf_counter()
        study = {}
        for method, step in MODES:
            searched, ptr = native.run(*inputs, method, step)
            assert np.array_equal(actual, searched)
            assert np.all(ptr[:, 0] == work[:, 0]) and np.all(ptr[:, 1] <= ptr[:, 0])
            study[method, step] = ptr
        t3 = time.perf_counter()
        times = {cfg: [] for cfg in MODES}
        for rep in range(rounds):
            for ix in rng.permutation(len(MODES)):
                method, step = MODES[ix]
                t = time.perf_counter_ns()
                pred, hits = native.run(*inputs, method, step, repeats)
                elapsed = (time.perf_counter_ns() - t) / repeats
                times[method, step].append(elapsed)
                raw.append(dict(book=bid, method=method, interval=step, round=rep, ns=elapsed))
                assert np.array_equal(pred, actual) and np.array_equal(hits, study[method, step])
        base = np.median(times["full", 1])
        directory, values, envelope = native.sizes()
        for (method, step), ptr in study.items():
            n = len(actual)
            issued, seen, checks = ptr.sum(0)
            tm = np.median(times[method, step])
            reports.append(
                dict(
                    book=bid,
                    method=method,
                    interval=step,
                    n=n,
                    correct=z.weights @ top,
                    total=issued,
                    read=seen,
                    fraction=seen / issued,
                    checks=checks,
                    early=(ptr[:, 1] < ptr[:, 0]).sum(),
                    changed=0,
                    ns=tm,
                    ns_per=tm / n,
                    ratio=base / tm,
                    headers=directory,
                    values=values,
                    extra=envelope if method == "heap" else 0,
                )
            )
        print(
            bid,
            len(actual),
            work[:, 0].sum(),
            round(t2 - t1, 3),
            round(time.perf_counter() - t3, 3),
            round(time.perf_counter() - t0, 2),
            flush=True,
        )
    tag = "threshold_" + split + ("_short" if trim else "")
    write(tag + "_precision", bits)
    write(tag + "_books", reports)
    write(tag + "_timings", raw)
    data = pd.DataFrame(reports)
    base = data[data.method == "full"].ns.to_numpy()
    rows = []
    for (method, step), df in data.groupby(["method", "interval"], sort=False):
        sample = rng.integers(len(base), size=(5000, len(base)))
        tm = df.ns.to_numpy()
        rates = base[sample].sum(1) / tm[sample].sum(1)
        n = df.n.sum()
        rows.append(
            dict(
                method=method,
                interval=step,
                n=n,
                books=len(base),
                total=df.total.sum(),
                read=df.read.sum(),
                fraction=df.read.sum() / df.total.sum(),
                checks=df.checks.sum(),
                early=df.early.sum(),
                changed=df.changed.sum(),
                top=df.correct.mean(),
                usec=tm.sum() / n / 1000,
                ratio=base.sum() / tm.sum(),
                lo=np.quantile(rates, 0.025),
                hi=np.quantile(rates, 0.975),
                extra=df.extra.sum(),
            )
        )
    write(tag, rows)
    print(tag, pd.DataFrame(rows).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["val", "test", "test_short"])
    p.add_argument("--rounds", type=int, default=13)
    p.add_argument("--repeats", type=int, default=40)
    a = p.parse_args()
    for name in a.splits:
        measure(name.split("_")[0], 24 if name.endswith("_short") else 0, a.rounds, a.repeats)

"""Fresh, distinct book requests. Time the entire three-view task, with one index per rule."""

import argparse
import time

import numpy as np
import pandas as pd

from src.collection import Collection, Reader, attributes
from src.coverage import kernel
from src.data import RESULTS
from src.level_batch import kernel as compiler
from src.runs import kernel as budgets
from src.word_views import MODES_TEXT, open_views
from src.wordfield import Library, engine

from .common import bootstrap, write
from .coverage_data import corpus

LIMITS = (364, 585, 695)
METRICS = ["full", "recall", "words", "sites", "pieces", "missing", "deleted"]


def validate(views, source, base, first, count, mode, limits=LIMITS):
    values = np.zeros((len(first), len(limits), len(METRICS)))
    old = [set() for _ in first]
    for k, (batch, cap) in enumerate(zip(views, limits, strict=True)):
        assert len(batch) == len(first)
        for i, row in enumerate(batch):
            seen = set()
            w = 0
            for v in row:
                text = " ".join(source[v.book][v.start : v.stop])
                assert text == v.text and 0 <= v.start < v.stop <= len(source[v.book])
                w += len(text.split())
                lo = base[v.book]
                group = set(range(lo + v.start, lo + v.stop))
                assert not group & seen
                seen |= group
            removed = len(old[i] - seen)
            assert mode == "exact" or removed == 0
            old[i] = seen
            truth = set(range(first[i], first[i] + count[i]))
            overlap = len(truth & seen)
            values[i, k] = [
                int(truth <= seen),
                overlap / count[i],
                w,
                len(seen),
                len(row),
                int(not seen),
                removed,
            ]
        assert values[:, k, 2].sum() <= len(first) * cap
        if mode not in ("pooled", "member_batch", "fraction_batch"):
            assert np.all(values[:, k, 2] <= cap)
    return values


def run(split, block, limit=None):
    rng = np.random.default_rng(1287)
    source, requests, group, keys, begin, length, edge = corpus(split)
    n = 10000 if split == "hold" else len(requests)
    if limit:
        n = min(n, limit)
    requests = requests[:n]
    assert len(set(keys[:n])) == len(set(requests)) == n
    base = {k: int(i) for k, i in zip(source, edge[:-1], strict=True)}
    name = "word_live_" + split + (f"_smoke{limit}" if limit else "")
    table = engine()
    kernel()
    compiler()
    budgets()
    t0 = time.perf_counter()
    model = Reader()
    t1 = time.perf_counter()
    library = Library(source, table)
    t2 = time.perf_counter()
    obj = Collection.__new__(Collection)
    obj.lib = library
    obj.reader = model
    obj.attrs = attributes(source)
    obj.cost = obj.attrs[:, 0].astype(int).clip(1)
    t3 = time.perf_counter()
    fields = dict(books=len(source), n=n, load=t1 - t0, library=t2 - t1, attrs=t3 - t2, block=block)
    print(split, fields, flush=True)
    write(name + "_setup", [fields])
    rows = []
    outcomes = {k: np.zeros((n, len(LIMITS), len(METRICS))) for k in MODES_TEXT}
    warm = [("Staff at the station", "and the train arrived.")]
    for mode in MODES_TEXT:
        open_views(obj, warm, mode)
    labels = np.arange(n) // block
    now = time.perf_counter()
    for lo in range(0, n, block):
        part = slice(lo, min(n, lo + block))
        q = requests[part]
        for slot, mode in enumerate(rng.permutation(MODES_TEXT).tolist()):
            start = time.perf_counter_ns()
            answer, details = open_views(obj, q, mode)
            elapsed = (time.perf_counter_ns() - start) * 1.0e-9
            rows.append(
                dict(
                    block=lo // block, n=len(q), slot=slot, method=mode, seconds=elapsed, **details
                )
            )
            outcomes[mode][part] = validate(answer, source, base, begin[part], length[part], mode)
        if lo % 1024 == 0 or lo + block >= n:
            print(split, lo + len(q), n, round(time.perf_counter() - now, 2), flush=True)
    write(name + "_blocks", rows)
    np.savez_compressed(RESULTS / (name + ".npz"), **outcomes)
    report(split, name, labels, group[:n], outcomes, pd.DataFrame(rows), fields)


def report(split, name, labels, group, outcomes, logs, fields):
    rng = np.random.default_rng(1590)
    blocks = logs.pivot(index="block", columns="method", values="seconds")
    sample = rng.integers(len(blocks), size=(4000, len(blocks)))
    methods = []
    pairs = []
    for arm, data in outcomes.items():
        setup = fields["library"] + fields["attrs"] + (0 if arm == "lexical" else fields["load"])
        seconds = blocks[arm].sum()
        parts = logs[logs.method == arm]
        slices = {v: parts[v].sum() for v in ("rank", "solve", "read", "render")}
        for j, cap in enumerate(LIMITS):
            v = data[:, j]
            methods.append(
                dict(
                    method=arm,
                    cap=cap,
                    books=fields["books"],
                    n=len(group),
                    setup=setup,
                    service=seconds,
                    total=setup + seconds,
                    **slices,
                    **dict(zip(METRICS, v.mean(0), strict=True)),
                    p95_words=np.quantile(v[:, 2], 0.95),
                    max_words=v[:, 2].max(),
                )
            )
            if j == 1:
                print(
                    split,
                    arm,
                    *[
                        round(x, 4)
                        for x in [v[:, 0].mean(), v[:, 2].mean(), v[:, 4].mean(), setup + seconds]
                    ],
                    flush=True,
                )
            if arm not in ["pooled", "path"]:
                continue
            for control, array in outcomes.items():
                if control == arm:
                    continue
                other = (
                    fields["library"]
                    + fields["attrs"]
                    + (0 if control == "lexical" else fields["load"])
                )
                ratio = (other + blocks[control].values[sample].sum(1)) / (
                    setup + blocks[arm].values[sample].sum(1)
                )
                lo, hi = np.quantile(ratio, [0.025, 0.975])
                delta = v - array[:, j]
                item = dict(
                    method=arm,
                    cap=cap,
                    control=control,
                    speed=(other + blocks[control].sum()) / (setup + seconds),
                    speed_lo=lo,
                    speed_hi=hi,
                )
                for key, idx, unit in [
                    ("book", 0, group),
                    ("batch", 0, labels),
                    ("pieces", 4, group),
                    ("words", 2, group),
                ]:
                    a, b, c = bootstrap(delta[:, idx], unit)
                    item[key] = a
                    item[key + "_lo"] = b
                    item[key + "_hi"] = c
                pairs.append(item)
    write(name, methods)
    write(name + "_diff", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--smoke", type=int)
    p.add_argument("splits", nargs="+", choices=["trial", "hold"])
    a = p.parse_args()
    for split in a.splits:
        run(split, a.block, a.smoke)

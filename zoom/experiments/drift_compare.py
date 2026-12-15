"""Run a source/query crossover, with all comparisons in original source coordinates."""

import copy
import gc
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
import pandas as pd
import torch

from src.address_changes import compare, mapped, prefixes
from src.data import CACHE, RESULTS
from src.review_tokens import Tape

from .common import write
from .context_live import Book, Engine
from .drift_cpu import INDEX, block, opened, recall
from .race_live import LOCK, TRIALS
from .volume_data import full

# Strings identify which inputs come from the low precision system.
COMPONENTS = ("dense", "fragments", "late")
INPUTS = {
    "cpu": ((), False, False),
    "bank": (COMPONENTS, False, False),
    "queries": ((), True, True),
    "bge": (("dense", "fragments"), True, False),
    "colbert": (("late",), False, True),
    "short_bank": (("fragments",), False, False),
    "long_bank": (("dense",), False, False),
    "token_bank": (("late",), False, False),
    "bge_questions": ((), True, False),
    "token_questions": ((), False, True),
    "half": (COMPONENTS, True, True),
    "repeat": (COMPONENTS, True, True),
}
CORE = ("archived", "cpu", "half", "repeat", "full")


def requests(servers, books, cpu, j, start, q):
    archived = block(j, start)
    if q != archived[0]:
        raise ArithmeticError("Input text changed")
    yield "archived", archived[1], archived[2]
    for name, (keys, query, late) in INPUTS.items():
        base = copy.copy(servers["half"])
        parts = books["half"].copy()
        for key in COMPONENTS:
            if key not in keys:
                parts[key] = cpu[key]
        if not (query and late):
            d, m = opened(j, start)
            if not query:
                base.dense = d
            if not late:
                base.multi = m
        a, z, _ = base.serve(parts, q)
        yield name, a, z
    a, z, _ = servers["full"].serve(books["full"], q)
    yield "full", a, z


def bank(engine, j, partial):
    servers = {}
    books = {}
    if partial:
        servers["half"] = servers["full"] = engine.builder
        parts, corpus, _ = engine.prepare(j)
        books["half"] = books["full"] = parts
        return servers, books, corpus
    servers["half"] = engine.builder
    books["half"], corpus, _ = engine.prepare(j)
    try:
        # The Book argument controls numerical precision. The default device stays the GPU.
        servers["full"] = Book(True)
        engine.builder = servers["full"]
        books["full"], other, _ = engine.prepare(j)
        if corpus["docs"] != other["docs"]:
            raise ArithmeticError("Source changed")
    finally:
        engine.builder = servers["half"]
    return servers, books, corpus


def trial(engine, j, smoke):
    servers, books, corpus = bank(engine, j, smoke)
    cpu = recall(j)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / "tape.npz"
        Tape.write(engine.reader.net.t, corpus["docs"], path)
        tape = Tape.open(path)
    questions = full(j)["questions"]
    log = []
    reports = []
    moments = []
    with np.load(LOCK / f"served-{j}.npz") as r:
        orig = r["ids"]
        earlier = {
            (method, mode): np.unpackbits(r[method + "|" + mode], axis=2, count=512).astype(bool)
            for method in ("zero", "fixed96")
            for mode in TRIALS
        }
    for start in range(0, len(questions), 32):
        q = questions[start : start + 32]
        ref = orig[start : start + len(q)]
        last = {}
        ids = attr = base_ids = base_z = None
        for name, a, z in requests(servers, books, cpu, j, start, q):
            if name == "archived":
                base_ids = a
                base_z = z
                if not np.array_equal(a, ref):
                    raise ArithmeticError("Unexpected archive")
            if name == "half":
                ids = a
                attr = z
            repeat = name == "repeat"
            compare_to = ids if repeat else base_ids
            prior = attr if repeat else base_z
            key = dict(book=j, start=start, arm=name, against="half" if repeat else "archived")
            for row in prefixes(compare_to, a):
                log.append(dict(**key, **row))
            moments.append(
                dict(
                    **key,
                    n=len(q),
                    same_id=(compare_to == a).all(1).sum(),
                    same_feature=(prior == z).all((1, 2)).sum(),
                    same_both=((prior == z).all((1, 2)) & (compare_to == a).all(1)).sum(),
                )
            )
            for method in ("zero", "fixed96") if name in CORE and not smoke else ("zero",):
                y, _, w, cost = engine.reader.serve((q, a, z), corpus, tape, method)
                if w.sum() != cost["reads"] or cost["reads"] != len(q) * (
                    96 if method == "fixed96" else 0
                ):
                    raise ArithmeticError("Mismatched reviews")
                for mode in TRIALS:
                    old = earlier[method, mode][start : start + len(q)]
                    got = mapped(a, y[mode])
                    if name == "half":
                        last[method, mode] = got
                    before = last[method, mode] if repeat else mapped(ref, old)
                    reports.append(dict(**key, method=method, mode=mode, **compare(before, got)))
            print(j, start, name, flush=True)
        if smoke:
            break
    return log, reports, moments


def run(smoke):
    if smoke:
        mx.set_default_device(mx.cpu)
    else:
        if mx.default_device() != mx.gpu:
            raise OSError("GPU required for precision comparison")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = Engine(smoke)
    rows, results, moments = [], [], []
    for j in INDEX[:1] if smoke else INDEX:
        start = perf_counter()
        a, b, c = trial(engine, j, smoke)
        rows.extend(a)
        results.extend(b)
        moments.extend(c)
        gc.collect()
        print("done", j, round(perf_counter() - start, 3), flush=True)
        if smoke:
            print(pd.DataFrame(c).query("arm=='cpu'").to_string(index=False), flush=True)
        else:
            for tag, data in (("sets", rows), ("views", results), ("inputs", moments)):
                write("context_drift_" + tag, data)
    if smoke:
        return
    table = pd.DataFrame(results)
    table["weighted"] = table.overlap * table.views
    metrics = [
        "n",
        "views",
        "changed",
        "changed_views",
        "old",
        "new",
        "retained",
        "lost",
        "added",
        "weighted",
    ]
    g = table.groupby(["arm", "against", "method", "mode"])[metrics].sum().reset_index()
    g["retention"] = g.retained / g.old
    g["jaccard"] = g.weighted / g.views
    g.to_csv(RESULTS / "context_drift_totals.csv", index=False)
    print(
        g.query("method=='fixed96' and mode=='single'").round(5).to_string(index=False), flush=True
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("smoke", "gpu"):
        raise ValueError("Choose smoke or gpu")
    with torch.inference_mode():
        run(sys.argv[1] == "smoke")

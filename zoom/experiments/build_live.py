"""CPU timed stream of blocks. Every policy reads new question text and materializes its own needs."""

import argparse
import gc
import pickle
import tempfile
from time import perf_counter as clock

import numpy as np
import orjson
import pandas as pd
import torch
from catboost import CatBoostClassifier

from src.acquire_service import (
    Index,
    Segment,
    demand,
    display,
    guided,
    light,
    prepare,
    signals,
)
from src.data import CACHE, RESULTS
from src.native import extension
from src.shelf import signed
from src.whole_rank import intercept

from .acquire_eval import Measure
from .acquire_fit import file, path
from .common import bootstrap, write
from .guide_fit import dest
from .hop_data import titles
from .hop_encode import array
from .literary_bert import PREFIX
from .price_live import System
from .volume_data import full

POLICY = ("lex", "guided", "late", "local", "uniform", "upside", "thin")
LAZY = ("uniform", "upside", "thin")


def deposit(item):
    # Load only the object that this process has just written.
    with tempfile.TemporaryFile(dir=CACHE) as f:
        pickle.dump(item, f, protocol=5)
        f.flush()
        size = f.tell()
        f.seek(0)
        return pickle.load(f), size


class Server(System):
    def __init__(self):
        super().__init__()
        self.readers = {}
        for tag in ("lex", "late"):
            t = clock()
            self.readers[tag] = CatBoostClassifier().load_model(str(file(tag)))
            self.times.append(
                dict(model="cost_" + tag, seconds=clock() - t, bytes=file(tag).stat().st_size)
            )

    def query(self, prompts):
        rows = self.multi.encode_query(prompts, batch_size=16, show_progress_bar=False)
        return [signed(array(z)) for z in rows]

    def dense_query(self, d, prompts):
        first = [PREFIX + q for q in prompts]
        q = self.dense.embed(first + prompts, 256, 32)[0]
        return (q @ d.T).reshape(2, len(prompts), len(d)).transpose(1, 0, 2)

    def inputs(self, docs):
        self.dense.tokenizer.enable_truncation(max_length=512)
        return np.array([len(t.ids) for t in self.dense.tokenizer.encode_batch(docs)])


def add(server, text, bank, ids):
    if not len(ids):
        return 0
    docs = [text.docs[k] for k in ids]
    more, size = deposit(Segment.create(ids, server.build(docs)))
    bank.add(more)
    return size


def setup(server, j, x):
    assets = {}
    costs = []
    for name in ("text", "sparse", "dense", "lengths", "late"):
        t = clock()
        if name == "late":
            value = Index(len(x["docs"]))
            size = add(server, assets["text"], value, np.arange(len(x["docs"])))
        elif name == "lengths":
            value, size = deposit(server.inputs(x["docs"]))
        else:
            value, size = deposit(server.prepare(name, x["docs"], x["offsets"]))
        price = clock() - t
        assets[name] = value
        costs.append(dict(book=j, item=name, seconds=price, bytes=size))
        print("prepare", j, name, round(price, 2), size, flush=True)
    return assets, costs


def needed(mode):
    keys = ["text", "sparse"]
    if mode == "guided":
        keys.append("dense")
    if mode == "upside":
        keys.append("lengths")
    if mode in ("guided", "late", "local"):
        keys.append("late")
    return keys


def batch(server, mode, props, bank, prompts):
    t0 = clock()
    text = props["text"]
    m = len(text.docs)
    lexical = signals(text, props["sparse"], prompts)
    if mode != "guided":
        data = prepare(text, lexical, prompts, server.readers["lex"])
        _, anchors, base = data
    size = 0
    added = 0
    if mode in LAZY:
        if mode == "upside":
            own = demand(base, anchors, bank.paid, props["lengths"], mode, 256)
        else:
            width = 32 if mode == "thin" else 256
            order = np.argsort(-base, axis=1, kind="stable")[:, :width]
            own = bank.paid.copy()
            own[order] = True
            own[anchors] = True
        extra = np.flatnonzero(own & ~bank.paid)
        t = clock()
        size = add(server, text, bank, extra)
        added = clock() - t
    t1 = clock()
    if mode == "lex":
        value = intercept(base)
        work = np.zeros(len(value), dtype=int)
    else:
        q = server.query(prompts)
        if mode == "guided":
            dense = server.dense_query(props["dense"], prompts)
            value, work = guided(text, prompts, lexical, dense, bank, q, server.models[1])
        else:
            value, work = light(
                data, bank, q, server.readers["late"], 256 if mode == "local" else None
            )
    t2 = clock()
    rank, price, count, results = display(text, value)
    elapsed = clock() - t0
    stats = dict(
        seconds=elapsed,
        build=added,
        bytes=size,
        first=t1 - t0 - added,
        read=t2 - t1,
        show=elapsed - (t2 - t0),
        built=int(bank.paid.sum()),
        docs=m,
        vectors=bank.tokens.sum(),
        tokens=int(work.sum()),
        output=sum(map(len, results)),
    )
    for a, b, k, out in zip(rank, price, count, results, strict=True):
        for ids, shown in zip((a[:8], a, b[:k]), orjson.loads(out), strict=True):
            assert [r[0] for r in shown] == list(ids)
            assert all(text.docs[j] == v and text.offsets[j] == p for j, p, v in shown)
    return rank, price, stats


def reference(j, mode, ev):
    if mode == "guided":
        with np.load(dest(j)) as f:
            value = intercept(f["pop"])
    else:
        with np.load(path(j)) as f:
            value = intercept(f["lex"] if mode == "lex" else f["late"])
    # Quantization drift is relative to the FULL model of the same family.
    from src.price_path import quantize

    cost = quantize(np.log(ev.lengths[:-1]))
    a, b = extension("acquire").order(value, value, cost, np.zeros_like(value, bool))[:2]
    return a, b


def assess(j, mode, ev, rank, price):
    a, b = reference(j, mode, ev)
    use = ev.use
    observed = ev.metrics(rank, price)
    control = ev.metrics(a, b)

    def score(arr):
        return arr[use].mean() if use.any() else np.nan

    common = [len(set(u).intersection(v)) / 8 for u, v in zip(rank[:, :8], a[:, :8], strict=True)]
    return dict(
        eligible=int(use.sum()),
        p8=score(observed["p8"]),
        p32=score(observed["p32"]),
        w1024=score(observed["w1024"]),
        fraction8=score(observed["fraction8"]),
        prior8=score(control["p8"]),
        prior32=score(control["p32"]),
        prior1024=score(control["w1024"]),
        ordered=(a[:, :8] == rank[:, :8]).all(1).mean(),
        shared=np.mean(common),
    )


def route(server, mode, props, fees, j, stream):
    book = {k: props[k] for k in needed(mode)}
    rows = []
    opened = []
    bank = book["late"] if "late" in book else Index(len(book["text"].docs))
    setup_price = sum(v["seconds"] for v in fees if v["item"] in book)
    setup_bytes = sum(v["bytes"] for v in fees if v["item"] in book)
    for lo in range(0, len(stream), 16):
        prompts = stream[lo : lo + 16]
        a, b, info = batch(server, mode, book, bank, prompts)
        rows.append(dict(book=j, method=mode, start=lo, n=len(prompts), **info))
        opened.append((a, b))
    charged = sum(x["seconds"] for x in rows)
    stats = dict(
        book=j,
        method=mode,
        n=len(stream),
        setup=setup_price,
        bytes=setup_bytes + sum(r["bytes"] for r in rows),
        ask=charged,
        first=setup_price + rows[0]["seconds"],
        total=charged + setup_price,
        added=sum(r["build"] for r in rows),
        built=rows[-1]["built"],
        vectors=rows[-1]["vectors"],
        tokens=sum(r["tokens"] for r in rows),
    )
    return rows, stats, tuple(np.vstack(c) for c in zip(*opened, strict=True))


@torch.inference_mode()
def run(server, j, pilot):
    data = full(j)
    if pilot:
        # The complete validation title and all requests are used. Shorten no book.
        assert j == 16
    assets, fees = setup(server, j, data)
    turns = []
    bills = []
    observed = {}
    questions = data["questions"]
    assert len(set(questions)) == len(questions)
    for mode in np.random.default_rng(90740 + j).permutation(POLICY).tolist():
        gc.collect()
        rows, cost, replies = route(server, mode, assets, fees, j, questions)
        turns.extend(rows)
        bills.append(cost)
        observed[mode] = replies
        print("asked", j, mode, round(cost["total"], 2), cost["built"], flush=True)
    # First access to labels or evaluation scores.
    ev = Measure(j)
    for row in bills:
        mode = row["method"]
        row.update(assess(j, mode, ev, *observed[mode]))
    return fees, turns, bills


def summary(name, bills):
    d = pd.DataFrame(bills)
    results = []
    for mode, x in d.groupby("method"):
        results.append(
            dict(
                method=mode,
                n=x.n.sum(),
                eligible=x.eligible.sum(),
                books=len(x),
                total=x.total.sum(),
                first=x["first"].sum(),
                write=x.setup.sum() + x.added.sum(),
                query=x.ask.sum() - x.added.sum(),
                bytes=x.bytes.sum(),
                docs=x.built.sum(),
                vectors=x.vectors.sum(),
                tokens=x.tokens.sum(),
                p8=x.p8.mean(),
                p32=x.p32.mean(),
                w1024=x.w1024.mean(),
                fraction8=x.fraction8.mean(),
                prior8=x.prior8.mean(),
                prior32=x.prior32.mean(),
                prior1024=x.prior1024.mean(),
                ordered=np.average(x.ordered, weights=x.n),
                shared=np.average(x.shared, weights=x.n),
            )
        )
    write(name, results)
    if len(d.book.unique()) < 2:
        return
    comparisons = []
    for model in LAZY:
        x = d[d.method == model].set_index("book").sort_index()
        for ref in POLICY:
            if model == ref:
                continue
            y = d[d.method == ref].set_index("book").sort_index()
            for metric in ("total", "first", "p8", "p32", "w1024"):
                if metric in ("total", "first"):
                    left = x[metric].to_numpy()
                    right = y[metric].to_numpy()
                    val = right.sum() / left.sum()
                    idx = np.random.default_rng(632104).integers(0, len(x), (10000, len(x)))
                    lo, hi = np.quantile(right[idx].sum(1) / left[idx].sum(1), [0.025, 0.975])
                    unit = "factor"
                else:
                    diff = (x[metric] - y[metric]).dropna()
                    val, lo, hi = bootstrap(diff.to_numpy(), diff.index.to_numpy(), n=10000)
                    unit = "difference"
                comparisons.append(
                    dict(method=model, ref=ref, metric=metric, unit=unit, value=val, lo=lo, hi=hi)
                )
    write(name + "_diff", comparisons)


def main(args):
    torch.set_num_threads(2)
    name = "build_live_" + args.part
    queue = titles("test") if args.part == "test" else [16]
    extension("acquire")
    extension("demand")
    server = Server()
    write(name + "_startup", server.times)
    rows, blocks, allfees = [], [], []
    for j in queue:
        gc.collect()
        fees, turns, bills = run(server, j, args.part == "pilot")
        rows.extend(bills)
        blocks.extend(turns)
        allfees.extend(fees)
        write(name + "_books", rows)
        write(name + "_blocks", blocks)
        write(name + "_parts", allfees)
        summary(name, rows)
    print(
        pd.read_csv(RESULTS / (name + ".csv"))[["method", "total", "first", "p8", "p32", "w1024"]]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["pilot", "test"])
    main(p.parse_args())

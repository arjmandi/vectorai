"""Time the entire same-device contextual reader. Only the audit uses old addresses."""

import gc
import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier

from src.data import CACHE, RESULTS
from src.native import extension
from src.review_tokens import Tape

from .common import write
from .context_device import Multiple, Single
from .race_live import LOCK, PLAN, POLICY, Worker
from .race_merge import TRIALS
from .race_times import report
from .reread_live import stamp
from .swift_eval import grade
from .swift_fit import State
from .swift_live import Context, compare
from .volume_data import BASE, full, titles
from .words_front import Builder, Estimate

ROLES = (
    "free",
    "zero",
    "fixed8",
    "fixed24",
    "fixed48",
    "fixed96",
    "small",
    "large",
    "cap8",
    "cap4",
    "cap2",
    "simple",
    "two",
)


class Book(Builder):
    def __init__(self, cpu):
        dtype = mx.float32 if cpu else mx.float16
        self.dense = Single(dtype)
        self.multi = Multiple(dtype)
        self.chapter = Estimate()
        self.topics = CatBoostClassifier().load_model(str(BASE / "topic-mixed--1.cbm"))


class Engine(Context):
    def __init__(self, cpu):
        start = stamp()
        extension("demand")
        self.builder = Book(cpu)
        ready = stamp()
        self.reader = Worker(
            json.loads(PLAN.read_bytes())["selected"], json.loads(POLICY.read_bytes())
        )
        self.options = {k: self.reader.options[k] for k in ROLES if not (cpu and k == "large")}
        loaded = stamp()
        for net in [self.reader.net, self.reader.small] + ([] if cpu else [self.reader.large]):
            assert np.isfinite(net.batch([("When?", "Tuesday.")], limit=384)).all()
        self.loads = dict(writer=ready - start, reader=loaded - ready, warm=stamp() - loaded)


class Labels(State):
    def __init__(self, j, ids):
        self.j = j
        self.ids = ids
        self.x = full(j)
        self.n = len(ids)
        self.words = np.array([len(t.split()) for t in self.x["docs"]], "i")
        self.cost = self.words[ids]
        self.labels()


def measure(j, engine, smoke):
    parts, corpus, index = engine.prepare(j)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / "tokens.npz"
        begin = stamp()
        Tape.write(engine.reader.net.t, corpus["docs"], path)
        tape = Tape.open(path)
        cache = stamp() - begin
        size = path.stat().st_size
    qs = full(j)["questions"]
    names = list(dict.fromkeys(engine.options.values()))
    rng = np.random.default_rng(59174 + j)
    charges = []
    samples = {name: {m: [] for m in TRIALS} for name in names}
    ids = []
    times = []
    if smoke:
        qs = qs[:1]
    for begin in range(0, len(qs), 32):
        q = qs[begin : begin + 32]
        start = stamp()
        a, z, bill = engine.builder.serve(parts, q)
        price = stamp() - start
        times.append(dict(book=j, start=begin, n=len(q), seconds=price, **bill))
        ids.append(a)
        for slot, name in enumerate(rng.permutation(names).tolist()):
            answers, first, width, counts = engine.reader.serve((q, a, z), corpus, tape, name)
            if (
                np.any(width < first)
                or counts["reads"] != sum(width)
                or counts["tokens"] > counts["padded"]
            ):
                raise ArithmeticError("Uncharged reply")
            if counts["quota"] >= 0 and counts["tokens"] > counts["quota"]:
                raise ArithmeticError("Allowance exceeded")
            charges.append(dict(book=j, start=begin, slot=slot, method=name, front=price, **counts))
            for mode in TRIALS:
                samples[name][mode].append(answers[mode])
            print(j, begin, name, counts["reads"], round(price + counts["seconds"], 3), flush=True)
    stats = dict(book=j, n=len(qs), cache=cache, cache_bytes=size, **index)
    if smoke:
        return {}, stats
    items = np.vstack(ids)
    assert items.shape == (len(qs), 512) and (np.diff(np.sort(items, axis=1), axis=1) > 0).all()
    v = Labels(j, items)
    assert v.x["docs"] == corpus["docs"] and np.array_equal(v.words, corpus["length"])
    frame = pd.DataFrame(charges)
    scores = []
    audit = []
    with np.load(LOCK / f"served-{j}.npz") as r:
        orig = r["ids"]
        for name in names:
            s = frame[frame.method == name]
            use = name not in ("free", "zero")
            base = index["context"] + use * cache
            memory = index["context_bytes"] + use * size
            meters = (
                s[
                    [
                        "front",
                        "reads",
                        "tokens",
                        "padded",
                        "verify",
                        "planning",
                        "seconds",
                        "response",
                    ]
                ]
                .sum()
                .to_dict()
            )
            warm = meters["front"] + meters["seconds"]
            bill = dict(
                **meters,
                build=base,
                bytes=memory,
                review=meters["seconds"],
                warm=warm,
                total=base + warm,
            )
            for mode in TRIALS:
                answer = np.concatenate(samples[name][mode])
                prior = np.unpackbits(r[name + "|" + mode], axis=2, count=512).astype(bool)
                scores.extend(grade(v, mode, answer, name, bill))
                audit.append(
                    dict(
                        book=j, method=name, mode=mode, n=v.n, **compare(answer, prior, items, orig)
                    )
                )
    return dict(blocks=charges, front=times, books=scores, audit=audit), stats


def reconcile(phase):
    tag = "context_live_" + phase

    def read(key):
        return pd.read_csv(RESULTS / (tag + "_" + key + ".csv"))

    plan = read("plan").set_index("role").method
    rows, blocks, setup = (
        read("books"),
        read("blocks"),
        read("index").set_index("book").sort_index(),
    )
    assert set(plan.index) == set(ROLES) and set(plan) == set(rows.method) == set(blocks.method)
    assert not rows.duplicated(["book", "method", "mode", "subset"]).any()
    assert not blocks.duplicated(["book", "start", "method"]).any()
    assert not blocks.duplicated(["book", "start", "slot"]).any()
    assert (blocks.tokens <= blocks.padded).all() and (blocks.response > 0).all()
    np.testing.assert_allclose(blocks.seconds, blocks.verify + blocks.other + blocks.planning)
    np.testing.assert_allclose(rows.warm, rows.review + rows.front)
    np.testing.assert_allclose(rows.total, rows.warm + rows.build)
    assert setup.n.sum() == (1953 if phase == "test" else 65)
    a = blocks.groupby(["method", "book"])[
        ["n", "reads", "tokens", "padded", "seconds", "response", "front"]
    ].sum()
    ref = (
        rows[(rows["mode"] == "single") & (rows.subset == "primary")]
        .set_index(["method", "book"])
        .sort_index()
    )
    np.testing.assert_allclose(ref[a.columns], a)
    full_ = a.loc["fixed96"]
    groups = np.where(setup.index == 37, 35, setup.index)
    logs = []
    tables = {}
    for role, method in plan.items():
        subset = rows[rows.method == method]
        b = blocks[blocks.method == method]
        if role.startswith("fixed"):
            np.testing.assert_array_equal(b.reads, b.n * int(role[5:]))
        if role.startswith("cap"):
            np.testing.assert_array_equal(b.quota, b.available // int(role[3:]))
        for (mode, view), row in subset.groupby(["mode", "subset"]):
            s = row.set_index("book").sort_index()
            assert s.index.equals(setup.index) and (s.n == setup.n).all()
            assert s["count"].eq(0).equals(s.complete.isna())
            if phase == "test" and view in ("primary", "four"):
                assert s["count"].sum() == (1861 if view == "primary" else 480)
            np.testing.assert_allclose(
                s.build, setup.context + (role not in ("zero", "free")) * setup.cache
            )
            s["reward"] = s.complete + 0.5 * s.fraction
            tables[role, mode, view] = s
            sums = (
                s[
                    [
                        "build",
                        "bytes",
                        "front",
                        "verify",
                        "review",
                        "warm",
                        "total",
                        "planning",
                        "response",
                    ]
                ]
                .sum()
                .to_dict()
            )
            logs.append(
                dict(
                    role=role,
                    method=method,
                    mode=mode,
                    subset=view,
                    n=s.n.sum(),
                    graded=s["count"].sum(),
                    books=s.complete.count(),
                    blocks=len(b),
                    **sums,
                    reads=s.reads.sum() / s.n.sum(),
                    tokens=s.tokens.sum() / s.n.sum(),
                    padded=s.padded.sum() / s.n.sum(),
                    token_share=s.tokens.sum() / full_.tokens.sum(),
                    padded_share=s.padded.sum() / full_.padded.sum(),
                    p95=np.quantile(b.front + b.seconds, 0.95),
                    **s[["complete", "fraction", "reward", "words"]].mean().to_dict(),
                )
            )
    diff, frontier = report(list(plan.index), tables, groups)
    write(tag, logs)
    write(tag + "_diff", diff)
    write(tag + "_frontier", frontier)
    t = pd.DataFrame(logs)
    print(
        t[(t.subset == "primary") & (t["mode"] == "single")][
            ["role", "warm", "total", "complete", "fraction"]
        ].to_string(index=False),
        flush=True,
    )


def run(phase):
    cpu = phase == "smoke"
    if cpu:
        mx.set_default_device(mx.cpu)
    else:
        test = pd.read_csv(RESULTS / "context_device_gpu.csv")
        assert len(test) == 14 and test.avg_cos.min() >= 0.999 and test.worst_cos.min() >= 0.92
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = Engine(cpu)
    tag = "context_live_" + phase
    if not cpu:
        write(tag + "_setup", [engine.loads])
        write(tag + "_plan", [dict(role=k, method=v) for k, v in engine.options.items()])
    output = {k: [] for k in ("blocks", "front", "books", "audit", "index")}
    with torch.inference_mode():
        for j in [16] if phase != "test" else titles("test"):
            log, index = measure(j, engine, cpu)
            if cpu:
                return
            log["index"] = [index]
            for k, items in log.items():
                output[k].extend(items)
                write(tag + "_" + k, output[k])
            gc.collect()
    reconcile(phase)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("smoke", "pilot", "test"):
        raise ValueError("use smoke, pilot or test")
    run(sys.argv[1])

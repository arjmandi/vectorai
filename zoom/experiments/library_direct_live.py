"""Interleave exactly bounded direct readers, faster approximate gates and the set rule."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.library_direct import leaf_bound, retrieve
from src.library_policy import rank_local

from .common import write
from .library_live import DEPTH, PREFIX, Host, Reply, respond, stage
from .library_report import Evaluation, extract
from .library_scalar import NAME, option, plans
from .library_times import COST, setup, times

BASE = ("bm", "bge", "rrf2", "top1", "top2", "top4", "count", "full", "step", "cheap", "cheap_all")
EXTRA = {
    "primary": ("logit", "sigmoid", "peak", "efficient", "mass", "peak_mass"),
    "cheap": ("logit", "sigmoid", "efficient", "mass", "peak", "peak_mass"),
}


def methods():
    settings = json.loads(NAME.read_bytes())
    suite = {}
    for kind in EXTRA:
        spec = plans(kind, settings)
        for tag in EXTRA[kind]:
            name = tag if kind == "primary" else "cheap_" + tag
            suite[name] = (kind, option(spec[tag]), spec[tag]["mass"])
    return suite


class Tournament(Host):
    def __init__(self, part):
        super().__init__(part)
        self.suite = methods()
        self.bounds = {key: leaf_bound(self.readers[self.plan[key]]) for key in EXTRA}

    def serve(self, tag, questions):
        if tag in BASE:
            return super().serve(tag, questions)
        t0 = clock()
        mode, spec, mass = self.suite[tag]
        name = self.plan[mode]
        setting = self.plan[name]
        model = self.readers[name]
        # The scalar policy needs no cardinality prediction.
        from src.library_route import posterior

        p = posterior((self.dictionary.fields(questions) @ self.router.coef) * self.router.rate)
        t1 = clock()
        vectors = dict(sse=self.sse.encode(questions, True))
        if mode == "primary":
            vectors["bge"] = self.net.embed([PREFIX + s for s in questions], 256)[0]
            vectors["raw"] = self.net.embed(questions, 256)[0]
        t2 = clock()
        calls = 0
        local = 0.0

        def lookup(book, rows):
            nonlocal calls, local
            t = clock()
            features = self.books[book].lookup(
                [questions[j] for j in rows],
                {k: v[rows] for k, v in vectors.items()},
                setting["mode"],
                context=setting["context"],
            )
            answer = rank_local(features, model, self.origin[book])
            local += clock() - t
            calls += 1
            return answer

        result = retrieve(p, lookup, spec, self.bounds[mode], mass=mass)
        out = {k: result.ids[:, :k] for k in DEPTH}
        touched = int((result.touched @ self.sizes).sum())
        t3 = clock()
        readings = extract(out[32], self.words)
        encoded = respond(out, readings, self.texts)
        t4 = clock()
        return Reply(
            out,
            readings,
            dict(
                method=tag,
                n=len(questions),
                total=t4 - t0,
                gate=t1 - t0,
                queries=t2 - t1,
                search=t3 - t2,
                local=local,
                output=t4 - t3,
                opened=int(result.opened.sum()),
                touched=touched,
                gap=0.0 if mass is None else np.nan,
                calls=calls,
                bytes=len(encoded),
            ),
        )


def execute(name):
    h = Tournament(stage(name))
    label = "library_rivals_" + name
    write(label + "_setup", [h.setup])
    qs = h.queries if name == "test" else h.queries[: (128 if name == "pilot" else 9)]
    for tag in ("bge", "bm", "count", "sigmoid", "cheap_mass", "rrf2"):
        h.serve(tag, ["What might a visitor discover in this story?", "What did she learn?"])
    rng = np.random.default_rng(998222)
    logs = []
    outputs = {}
    for lo in range(0, len(qs), 128):
        ask = qs[lo : lo + 128]
        block = {}
        for i, k in enumerate(rng.permutation([*BASE, *h.suite]).tolist()):
            a = h.serve(k, ask)
            row = dict(offset=lo, position=i, **a.measure)
            logs.append(row)
            print(lo, k, round(row["total"], 3), row["opened"], flush=True)
            block[k] = a
            for level in DEPTH:
                outputs.setdefault(k + "_" + str(level), []).append(a.views[level])
        for fixed, adaptive in (("full", "count"), ("full", "step"), ("cheap_all", "cheap")):
            for k in DEPTH:
                np.testing.assert_array_equal(block[adaptive].views[k], block[fixed].views[k])
        write(label + "_blocks", logs)
    np.savez_compressed(
        RESULTS / (label + "_predictions.npz"), **{k: np.vstack(v) for k, v in outputs.items()}
    )


def report():
    name = "library_rivals_test"
    truth = Evaluation("test")
    suite = methods()
    data = pd.read_csv(RESULTS / (name + "_blocks.csv"))
    assert not data.duplicated(["offset", "method"]).any()
    assert set(data.method) == set(BASE) | set(suite)
    assert (data.groupby("offset").method.nunique() == len(BASE) + len(suite)).all()
    m = pd.read_csv(RESULTS / "library_fit_books_test.csv").sum(numeric_only=True)
    s = pd.read_csv(RESULTS / (name + "_setup.csv")).iloc[0]
    extra = {}
    bills = []
    keep = truth.book.groups["primary"]
    with np.load(RESULTS / (name + "_predictions.npz")) as a:
        for tag in (*BASE, *suite):
            v = {k: a[tag + "_" + str(k)] for k in DEPTH}
            truth.evaluate(tag, v)
            row = data[data.method == tag]
            n = len(v[8])
            assert n == len(keep) and n == row.n.sum()
            d = row[list(COST)].sum().to_dict()
            for k in DEPTH:
                x = truth.table[tag, "at" + str(k)][keep]
                d["complete" + str(k)], d["coverage" + str(k)] = x.mean(0)
            ref = ("cheap" if tag.startswith("cheap_") else "count") if tag in suite else tag
            prep, size = setup(s, m, ref)
            extra[tag] = prep
            d.update(
                method=tag,
                prep=prep,
                indexed=size,
                n=n,
                eligible=keep.sum(),
                ms=1000 * d["total"] / n,
                p95=1000 * np.quantile(row.total / row.n, 0.95),
                scans=d["opened"] / n,
                fraction=d["touched"] / (m.n * n),
            )
            d["all"] = prep + d["total"]
            bills.append(d)
    truth.finish(name, "count", extra=("mass", "efficient", "sigmoid", "cheap_mass", "cheap"))
    times(data, pd.DataFrame(bills).set_index("method"), extra, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pilot", "smoke", "test", "report"])
    args = p.parse_args()
    if args.task == "report":
        report()
    else:
        execute(args.task)

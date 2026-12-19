"""Stable content across a whole reading path, with rewrite and shared-bank controls."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson

from src.admission import admission, choose
from src.data import OUT, RESULTS
from src.joint import Joint
from src.overview import BUDGETS, overlap, render, tokens

from .common import bootstrap, write
from .scidata import load


def measurement(rec, f, views):
    lengths = f["lens"]
    texts = render(rec["sentences"], views)
    scores = []
    words = []
    covered = set()
    new = []
    lost = []
    drops = []
    for j, (s, ids, reference) in enumerate(zip(texts, views, rec["targets"], strict=True)):
        assert len(set(ids)) == len(ids) and ids == sorted(ids)
        n = len(s.split())
        assert n <= BUDGETS[j] and n == sum(lengths[ids])
        words.append(n)
        scores.append(overlap(tokens(s), tokens(reference)))
        new.append(lengths[list(set(ids) - covered)].sum())
        covered.update(ids)
        if j > 0:
            dropped = set(views[j - 1]) - set(ids)
            lost.append(int(bool(dropped)))
            drops.append(int(lengths[list(dropped)].sum()))
    y = np.asarray(scores)
    return dict(
        macro=y[:, 2].mean(),
        short=y[0, 2],
        medium=y[1, 2],
        long=y[2, 2],
        r1=y[:, 0].mean(),
        r2=y[:, 1].mean(),
        words_0=words[0],
        words_1=words[1],
        words_2=words[2],
        unique=sum(new),
        new_1=new[1],
        new_2=new[2],
        transitions=sum(lost),
        lost_first=lost[0],
        lost_middle=lost[1],
        lost_words=sum(drops),
        empty=int(not words[0]),
    )


def select():
    cfg = {}
    for power, div in product([0.65, 0.8, 0.9], [0.0, 0.20]):
        for weight, tau, last in product([0.06, 0.18, 0.4], [0.08, 0.35], [0.0, 0.12]):
            cfg[len(cfg)] = dict(
                power=power,
                div=div,
                strength=weight,
                temperature=tau,
                at_last=last,
                kind="progressive",
            )
        for k in ["forward", "bank", "bank_nested", "rewrite", "progressive"]:
            cfg[len(cfg)] = dict(
                power=power, div=div, kind=k, strength=0.0, temperature=0.13, at_last=0.0
            )
    model = Joint()
    cases = []
    start = time.perf_counter()
    for i, r in enumerate(load("tune")):
        f = model.prepare(r["sentences"], r["title"])
        dedup = {}
        rows = []
        for _key, p in cfg.items():
            seq = choose(model, f, **p)
            path = tuple(tuple(s) for s in seq)
            if path not in dedup:
                dedup[path] = measurement(r, f, seq)
            rows.append(dedup[path]["macro"])
        cases.append(rows)
        if (i + 1) % 10 == 0:
            print("tune", i + 1, round(time.perf_counter() - start, 2), flush=True)
    scores = np.array(cases).mean(0)
    rows = [dict(**p, macro=scores[k]) for k, p in cfg.items()]
    write("path_selection", rows)

    def opt(test):
        eligible = [i for i, p in cfg.items() if test(p)]
        return cfg[max(eligible, key=lambda j: scores[j])]

    settings = {"prices": opt(lambda p: p["strength"] > 0)}
    for k in ["rewrite", "forward", "bank", "bank_nested", "progressive"]:
        settings[k] = opt(lambda p, k=k: p["kind"] == k and not p["strength"])
    print(settings, flush=True)
    (OUT / "path.json").write_text(json.dumps(settings, indent=2) + "\n")


def measure(split):
    config = json.loads((OUT / "path.json").read_text())
    jointcfg = json.loads((OUT / "joint.json").read_text())
    model = Joint()
    details = []
    records = []
    diagnostic = []
    times = []
    start = time.perf_counter()
    for i, r in enumerate(load(split)):
        begin = time.perf_counter()
        f = model.prepare(r["sentences"], r["title"])
        prepared = time.perf_counter()
        opts = config["prices"]
        dual = admission(f, opts["temperature"])
        initial = choose(model, f, **opts)
        freeze = time.perf_counter()
        paths = {tag: choose(model, f, **p) for tag, p in config.items()}
        assert paths["prices"] == initial
        paths["no_cost"] = choose(model, f, **{**opts, "strength": 0.0, "at_last": 0.0})
        paths["previous"] = model.plan(f, **jointcfg["joint"])
        paths["previous_rewrite"] = model.plan(f, **jointcfg["individual"])
        sizes = [int(sum(f["lens"][s])) for s in initial]
        paths["matched_rewrite"] = choose(model, f, **config["rewrite"], caps=sizes)
        paths["matched_previous"] = model.plan(f, **{**jointcfg["individual"], "cap": sizes})
        for steps in [1, 4, 16, 128]:
            price = admission(f, opts["temperature"], "gradient", steps)
            seq = choose(model, f, **opts, mode="gradient", steps=steps)
            diagnostic.append(
                dict(
                    id=r["id"],
                    steps=steps,
                    dual_steps=dual.steps,
                    dual_residual=dual.error,
                    used=price.steps,
                    residual=price.error,
                    objective_diff=price.objective - dual.objective,
                    price_error=np.max(abs(dual.price - price.price)),
                    changed_first=int(seq[0] != initial[0]),
                    changed=int(seq != initial),
                    macro=measurement(r, f, seq)["macro"],
                )
            )
        times.append(
            dict(id=r["id"], n=len(f["lens"]), prepare=prepared - begin, solve=freeze - prepared)
        )
        for name, seq in paths.items():
            dat = measurement(r, f, seq)
            if name in ["no_cost", "previous", "prices", "progressive", "bank_nested"]:
                assert dat["transitions"] == 0
            if "rewrite" not in name and name != "matched_previous":
                assert dat["unique"] <= 224
            details.append(dict(id=r["id"], source=r["source"], method=name, **dat))
            records.append(dict(index=i, id=r["id"], method=name, path=seq))
        if (i + 1) % 32 == 0:
            print(split, i + 1, round(time.perf_counter() - start, 1), flush=True)
    name = "path_" + split
    (RESULTS / (name + "_paths.json")).write_bytes(orjson.dumps(records))
    write(name + "_detail", details)
    write(name + "_field", diagnostic)
    write(name + "_cost", times)
    labels = list(dat)
    arrays = {
        k: np.array([[v[u] for u in labels] for v in details if v["method"] == k]) for k in paths
    }
    output = [
        dict(method=k, n=len(a), **dict(zip(labels, a.mean(0), strict=True)))
        for k, a in arrays.items()
    ]
    write(name, output)
    paired = []
    for k, x in arrays.items():
        for metric in ["macro", "short", "medium", "long", "unique", "lost_words", "r2"]:
            j = labels.index(metric)
            m, lower_ci, h = bootstrap(arrays["prices"][:, j] - x[:, j], np.arange(len(x)))
            paired.append(dict(control=k, metric=metric, delta=m, lo=lower_ci, hi=h))
    write(name + "_paired", paired)
    for r in output:
        print(
            r["method"],
            *[
                round(r[k], 4)
                for k in ["macro", "short", "medium", "long", "unique", "transitions"]
            ],
            flush=True,
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "select":
            select()
        else:
            measure(s)

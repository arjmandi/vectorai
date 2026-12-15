"""Chronological and cross-venue evaluation with explicit folding, visibility and exposure."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson
import pandas as pd

from src.data import OUT, RESULTS
from src.folding import History
from src.outlines import Outline
from src.planner import Planner

from .common import bootstrap, write
from .path_eval import measurement
from .potential_eval import utility
from .potential_fit import rewards
from .scidata import load


def forecast(new, old, direct, amount=0.0, mix=0.0, scale=0.0, weight=(1.0, 1.0, 1.0)):
    scores = [(1.0 - amount) * a + amount * b for a, b in zip(new, old, strict=True)]
    return utility(scores, direct, weight, mix, scale)


def select():
    configs = [
        dict(amount=a, mix=m, scale=s, weight=w)
        for a, m, s, w in product(
            [0.0, 0.20, 0.45, 0.70, 1.0],
            [0.0, 0.12, 0.3],
            [0.0, 0.55],
            [(1, 1, 1), (2, 1, 1), (1, 0.5, 1.5), (1, 1, 2)],
        )
    ]
    model = Outline()
    total = {k: [] for k in ["nested", "independent"]}
    for i, r in enumerate(load("reading_tune")):
        g, f, _ = model.compile(r["sentences"], r["title"])
        v = model.estimate(g, f)
        old, x = model.original(g, f)
        y = [rewards(f["seq"], s, t) for s, t in zip(g.vertices, r["targets"], strict=True)]
        scores = [forecast(v, old, x, **q) for q in configs]
        for kind in total:
            total[kind].append(
                [[vals[k] for vals, k in zip(y, g.choose(u, kind), strict=True)] for u in scores]
            )
        if (i + 1) % 64 == 0:
            print("choice", i + 1, flush=True)
    data = []
    cfg = {}
    for k in total:
        a = np.mean(total[k], axis=0)
        cfg[k] = configs[int(a.mean(1).argmax())]
        for j, q in enumerate(configs):
            data.append(
                dict(
                    method=k,
                    index=j,
                    **q,
                    short=a[j, 0],
                    medium=a[j, 1],
                    long=a[j, 2],
                    macro=a[j].mean(),
                )
            )
    # Fixed after the exploratory history run. Utility is summed, hence 0.003 per screen.
    cfg["allowance"] = 0.009
    print(cfg, flush=True)
    write("outline_select", data)
    (OUT / "outline.json").write_text(json.dumps(cfg, indent=2) + "\n")


def fit_paths(g, f, net, old, direct, cfg):
    joint = forecast(net, old, direct, **cfg["nested"])
    single = forecast(net, old, direct, **cfg["independent"])
    shared = forecast(
        net, old, direct, amount=cfg["independent"]["amount"], mix=cfg["independent"]["mix"]
    )
    paths = {}
    for name, u, method in [
        ("strict", joint, "nested"),
        ("local", joint, "greedy"),
        ("same_free", joint, "independent"),
        ("free", single, "independent"),
        ("plain", net, "nested"),
        ("plain_free", net, "independent"),
        ("same_strict", shared, "nested"),
    ]:
        paths[name] = g.read(g.choose(u, method))
    memory = History(g.vertices, f["lens"])
    # The independent choice is invariant to positive per-level weights and rescalings.
    sc = memory.utility(shared)
    choice = memory.choose(sc)
    assert np.isclose(choice.value, sc[tuple(g.choose(single, "independent"))])
    budget = int(sum(f["lens"][paths["strict"][-1]]))
    mask = {}
    for name, cap, pin, eps in [
        ("capped", 224, False, None),
        ("matched", budget, False, None),
        ("pin", 224, True, None),
        ("fold", 224, False, cfg["allowance"]),
        ("fold_matched", budget, False, cfg["allowance"]),
        ("fold_pin", 224, True, cfg["allowance"]),
    ]:
        d = memory.choose(sc, cap, pin, eps)
        paths[name] = g.read(d.index)
        mask[name] = d
    return paths, mask


def run(split):
    baseline = Planner()
    model = Outline()
    cfg = json.loads((OUT / "outline.json").read_text())
    oldcfg = json.loads((OUT / "views.json").read_text())
    rows = []
    info = []
    output = []
    begin = time.perf_counter()
    for i, r in enumerate(load("reading_" + split)):
        s = r["sentences"]
        a = baseline.model.compile(r["baseline"], r["title"])
        raw, lin = baseline.model.estimate(*a)
        ref = {}
        for name, mode in [("before", "nested"), ("before_free", "independent")]:
            idx = a[0].choose(utility(raw, lin, **oldcfg[mode]), mode)
            ref[name] = a[0].read(idx)
        start = time.perf_counter()
        g, f, small = model.compile(s, r["title"])
        net = model.estimate(g, f)
        old, x = model.original(g, f)
        b = time.perf_counter()
        paths, mask = fit_paths(g, f, net, old, x, cfg)
        stop = time.perf_counter()
        u, d = model.original(small, f)
        paths["new_bounds"] = small.read(small.choose(utility(u, d, **oldcfg["nested"])))
        paths["new_bounds_free"] = small.read(
            small.choose(utility(u, d, **oldcfg["independent"]), "independent")
        )
        paths["new_graph"] = g.read(g.choose(utility(old, x, **oldcfg["nested"])))
        paths["new_graph_free"] = g.read(
            g.choose(utility(old, x, **oldcfg["independent"]), "independent")
        )
        v = model.estimate(small, f)
        paths["new_fit"] = small.read(small.choose(forecast(v, u, d, **cfg["nested"])))
        paths["new_fit_free"] = small.read(
            small.choose(forecast(v, u, d, **cfg["independent"]), "independent")
        )
        # No model or operating point uses these reference-aware diagnostics.
        y = [rewards(f["seq"], z, t) for z, t in zip(g.vertices, r["targets"], strict=True)]
        paths["oracle"] = g.read(g.choose(y))
        paths["oracle_free"] = g.read(g.choose(y, "independent"))
        for name, seq in {**paths, **ref}.items():
            if name in ref:
                z = measurement(dict(r, sentences=r["baseline"]), a[1], seq)
            else:
                z = measurement(r, f, seq)
                if name in mask:
                    d0 = mask[name]
                    assert (
                        z["unique"] == d0.unique
                        and z["lost_words"] == d0.hidden
                        and d0.unique <= 224
                    )
                    if name.startswith("fold"):
                        assert d0.regret <= cfg["allowance"] + 1.0e-10
                for view in seq:
                    assert all(
                        r["offsets"][v] + len(s[v]) <= r["offsets"][w]
                        for v, w in zip(view, view[1:], strict=False)
                    )
            if name in {
                "before",
                "strict",
                "same_strict",
                "plain",
                "new_graph",
                "new_fit",
                "new_bounds",
                "local",
                "oracle",
            }:
                assert not z["transitions"] and z["unique"] <= 224
            rows.append(dict(id=r["id"], source=r["source"], method=name, panel=split, **z))
            output.append(dict(id=r["id"], method=name, path=seq))
        info.append(
            dict(
                id=r["id"],
                source=r["source"],
                panel=split,
                sentences=len(s),
                initial=len(r["baseline"]),
                list_found=int("layout_run" in f),
                vertices=sum(map(len, g.vertices)),
                paths=g.paths,
                total=int(np.prod(list(map(len, g.vertices)))),
                compile_s=b - start,
                plan_s=stop - b,
                fold_loss=mask["fold"].regret,
                pin_loss=mask["fold_pin"].regret,
            )
        )
        if (i + 1) % 32 == 0:
            print(split, i + 1, round(time.perf_counter() - begin, 1), flush=True)
    write("outline_" + split + "_detail", rows)
    write("outline_" + split + "_diagnostics", info)
    (RESULTS / f"outline_{split}_paths.json").write_bytes(orjson.dumps(output))


def table(name):
    if name == "all":
        t = pd.concat(
            [pd.read_csv(RESULTS / f"outline_{j}_detail.csv") for j in ["future", "transfer"]]
        )
    else:
        t = pd.read_csv(RESULTS / f"outline_{name}_detail.csv")
    out = []
    detail = []
    for src in ["all", "llm_generated", "rule_validated"]:
        x = t if src == "all" else t[t.source == src]
        arms = {m: q.sort_values("id") for m, q in x.groupby("method", sort=False)}
        n = len(arms["strict"])
        for method, r in arms.items():
            assert np.array_equal(r.id.values, arms["strict"].id.values)
            out.append(dict(source=src, method=method, n=n, **r.mean(numeric_only=True).to_dict()))
        for winner in [
            "strict",
            "fold",
            "fold_pin",
            "capped",
            "new_bounds",
            "new_graph",
            "free",
            "oracle",
        ]:
            controls = {
                "strict": [
                    "before",
                    "before_free",
                    "new_bounds",
                    "new_graph",
                    "new_fit",
                    "free",
                    "same_free",
                    "local",
                    "matched",
                    "capped",
                    "plain",
                    "fold",
                ],
                "fold": [
                    "before",
                    "before_free",
                    "strict",
                    "free",
                    "same_free",
                    "capped",
                    "matched",
                    "fold_pin",
                ],
                "fold_pin": ["strict", "free", "pin"],
                "capped": ["strict", "free"],
                "new_bounds": ["before"],
                "new_graph": ["new_bounds"],
                "free": ["before_free", "new_graph_free"],
                "oracle": ["oracle_free"],
            }[winner]
            for control in controls:
                a, b = arms[winner], arms[control]
                for k in ["macro", "short", "medium", "long", "unique", "lost_words", "r2"]:
                    delta, lo, hi = bootstrap(a[k].values - b[k].values, np.arange(n), n=2500)
                    detail.append(
                        dict(
                            source=src,
                            method=winner,
                            control=control,
                            metric=k,
                            n=n,
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    write("outline_" + name, out)
    write("outline_" + name + "_diff", detail)
    for r in out:
        if r["source"] == "all":
            print(
                name,
                r["method"],
                *[
                    round(r[k], 5)
                    for k in ["macro", "short", "medium", "long", "unique", "lost_words"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        elif job == "combined":
            table("all")
        else:
            run(job)
            table(job)

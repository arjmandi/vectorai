"""Measure the learned potential against the same candidate graph without retention."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson
import pandas as pd

from src.admission import choose
from src.data import OUT, RESULTS
from src.views import Potential

from .common import bootstrap, write
from .path_eval import measurement
from .potential_fit import rewards
from .scidata import load


def utility(net, base, weight=(1.0, 1.0, 1.0), mix=0.0, scale=0.0):
    # Only blend comparable differences. Additive paper constants have no effect.
    u = []
    for i, (v, x) in enumerate(zip(net, base, strict=True)):
        y = v - v.mean()
        ys = max(y.std(), 1.0e-6)
        xs = max(x.std(), 1.0e-6)
        if mix == 1.0:
            # The linear comparator has no access to the whole-view model.
            u.append(weight[i] * x * xs ** (-scale))
        else:
            z = (1.0 - mix) * y + mix * x * ys / xs
            u.append(weight[i] * z * ys ** (-scale))
    return u


def options():
    return [
        dict(weight=w, mix=h, scale=s)
        for w, h, s in product(
            [(1.0, 1.0, 1.0), (1.0, 1.0, 2.0), (2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 0.5, 2.0)],
            [0.0, 0.20, 0.45, 0.70, 1.0],
            [0.0, 0.65],
        )
    ]


def calibrate():
    m = Potential()
    settings = options()
    scores = {name: [] for name in ["nested", "independent", "greedy"]}
    for i, r in enumerate(load("views_tune")):
        g, f = m.compile(r["sentences"], r["title"])
        net, base = m.estimate(g, f)
        y = [rewards(f["seq"], s, t) for s, t in zip(g.vertices, r["targets"], strict=True)]
        for kind in scores:
            totals = []
            for params in settings:
                idx = g.choose(utility(net, base, **params), kind)
                totals.append([v[j] for j, v in zip(idx, y, strict=True)])
            scores[kind].append(totals)
        if (i + 1) % 32 == 0:
            print("select", i + 1, flush=True)
    table = []
    config = {}
    for k, data in scores.items():
        means = np.mean(data, axis=0)
        config[k] = settings[int(means.mean(1).argmax())]
        for j, q in enumerate(settings):
            table.append(
                dict(
                    method=k,
                    index=j,
                    weights=" ".join(map(str, q["weight"])),
                    scale=q["scale"],
                    mix=q["mix"],
                    macro=means[j].mean(),
                    short=means[j, 0],
                    medium=means[j, 1],
                    long=means[j, 2],
                )
            )
        if k == "nested":
            idx = [j for j, z in enumerate(settings) if z["mix"] == 1.0]
            config["linear"] = settings[idx[int(means[idx].mean(1).argmax())]]
    write("views_select", table)
    (OUT / "views.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)


def aggregate(name, details):
    df = pd.DataFrame(details)
    columns = list(df.columns[4:])
    table = []
    pairs = []
    for source in ["all", "llm_generated", "rule_validated"]:
        sub = df if source == "all" else df[df.source == source]
        if not len(sub):
            continue
        arms = {m: q.sort_values("id") for m, q in sub.groupby("method", sort=False)}
        n = len(arms["nested"])
        for method, x in arms.items():
            assert np.array_equal(x.id.values, arms["nested"].id.values)
            table.append(dict(source=source, method=method, n=n, **x[columns].mean().to_dict()))
            if method == "nested":
                continue
            for metric in ["short", "medium", "long", "macro", "unique", "r2"]:
                y = arms["nested"][metric].to_numpy() - x[metric].to_numpy()
                delta, lo, hi = bootstrap(y, np.arange(n), n=2500)
                pairs.append(
                    dict(
                        source=source,
                        control=method,
                        metric=metric,
                        delta=delta,
                        lo=lo,
                        hi=hi,
                        wins=int((y > 0).sum()),
                        losses=int((y < 0).sum()),
                    )
                )
    write(name, table)
    write(name + "_diff", pairs)
    for r in table:
        if r["source"] == "all":
            print(
                name,
                r["method"],
                *[
                    round(r[k], 5)
                    for k in [
                        "macro",
                        "short",
                        "medium",
                        "long",
                        "unique",
                        "lost_first",
                        "lost_middle",
                    ]
                ],
                flush=True,
            )


def assess(split):
    name = "views_" + split
    m = Potential()
    config = json.loads((OUT / "views.json").read_text())
    old = json.loads((OUT / "joint.json").read_text())
    baseline = json.loads((OUT / "path.json").read_text())
    outputs = []
    details = []
    diag = []
    t0 = time.perf_counter()
    for i, r in enumerate(load(name)):
        start = time.perf_counter()
        g, f = m.compile(r["sentences"], r["title"])
        t1 = time.perf_counter()
        net, base = m.estimate(g, f)
        t2 = time.perf_counter()
        u = utility(net, base, **config["nested"])
        idx = g.choose(u, "nested")
        t3 = time.perf_counter()
        independent = g.choose(u, "independent")
        best = sum(v[j] for j, v in zip(idx, u, strict=True))
        relaxed = sum(v[j] for j, v in zip(independent, u, strict=True))
        assert best <= relaxed + 1.0e-7
        paths = {
            "nested": g.read(idx),
            "same_greedy": g.read(g.choose(u, "greedy")),
            "same_free": g.read(independent),
        }
        for tag in ["independent", "greedy", "linear"]:
            paths[tag] = g.read(
                g.choose(utility(net, base, **config[tag]), tag if tag != "linear" else "nested")
            )
        paths["pure"] = g.read(g.choose(net))
        paths["joint"] = m.joint.plan(f, **old["joint"])
        paths["separate"] = m.joint.plan(f, **old["individual"])
        paths["forward"] = choose(m.joint, f, **baseline["forward"])
        paths["prior_rewrite"] = choose(m.joint, f, **baseline["rewrite"])
        paths["prior_prices"] = choose(m.joint, f, **baseline["prices"])
        caps = [sum(f["lens"][s]) for s in paths["nested"]]
        paths["matched"] = m.joint.plan(f, **old["individual"], cap=caps)
        restricted = [
            np.array([np.sum(f["lens"][list(s)]) <= cap for s in states])
            for states, cap in zip(g.vertices, caps, strict=True)
        ]
        u0 = utility(net, base, **config["independent"])
        paths["matched_views"] = g.read(
            [int(np.where(ok, y, -np.inf).argmax()) for ok, y in zip(restricted, u0, strict=True)]
        )
        # Every production method is now finished. Outcome-aware oracle diagnostic below.
        labels = [rewards(f["seq"], s, t) for s, t in zip(g.vertices, r["targets"], strict=True)]
        paths["oracle_nested"] = g.read(g.choose(labels))
        paths["oracle_free"] = g.read(g.choose(labels, "independent"))
        diag.append(
            dict(
                id=r["id"],
                sentences=len(f["lens"]),
                first=len(g.vertices[0]),
                middle=len(g.vertices[1]),
                last=len(g.vertices[2]),
                paths=g.paths,
                compile_s=t1 - start,
                predict_s=t2 - t1,
                plan_s=t3 - t2,
                relaxation_cost=relaxed - best,
            )
        )
        for method, path in paths.items():
            y = measurement(r, f, path)
            if method in {
                "nested",
                "pure",
                "same_greedy",
                "linear",
                "greedy",
                "joint",
                "prior_prices",
                "oracle_nested",
            }:
                assert not y["transitions"] and y["unique"] <= 224
            if method.startswith("matched"):
                assert all(y[f"words_{j}"] <= cap for j, cap in enumerate(caps))
            details.append(dict(id=r["id"], source=r["source"], method=method, position=i, **y))
            outputs.append(dict(id=r["id"], method=method, path=path))
        if (i + 1) % 64 == 0:
            print(split, i + 1, round(time.perf_counter() - t0, 1), flush=True)
    (RESULTS / (name + "_paths.json")).write_bytes(orjson.dumps(outputs))
    write(name + "_detail", details)
    write(name + "_diagnostics", diag)
    aggregate(name, details)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            calibrate()
        elif job == "combined":
            combined = pd.concat(
                [pd.read_csv(RESULTS / f"views_{s}_detail.csv") for s in ["icml", "neurips"]]
            )
            aggregate("views_all", combined.to_dict("records"))
        else:
            assess(job)

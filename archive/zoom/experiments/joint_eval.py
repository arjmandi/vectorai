"""Plan in advance and compare with greedy nesting and independently chosen extracts."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson

from src.data import OUT, RESULTS
from src.increments import IncrementReader
from src.joint import Joint
from src.overview import BUDGETS, overlap, rank_levels, render, tokens

from .common import write
from .scidata import load
from .zoom_eval import Learned


def score(split, settings, name, full=False):
    model = Joint()
    prev = IncrementReader()
    static = Learned()
    old = json.loads((OUT / "sci_policy.json").read_text())
    org = json.loads((OUT / "increment_policy.json").read_text())["increment"]
    rows = []
    paths = []
    t = time.perf_counter()
    for i, r in enumerate(load(split)):
        f = model.prepare(r["sentences"], r["title"])
        f = static(f)
        refs = [tokens(s) for s in r["targets"]]
        choices = {k: model.plan(f, **v) for k, v in settings.items()}
        if full:
            new = choices["joint"]
            assert set(new[0]) <= set(new[1]) <= set(new[2])
            sizes = [int(sum(f["lens"][s])) for s in new]
            f["first"] = prev.prepare(r["sentences"], r["title"])["first"]
            for k, opts in [("increment", org), ("same_separate", dict(**org, independent=True))]:
                choices[k] = prev.select(f, **opts)
            for k in ["fit_mmr", "lead", "lexrank", "linear", "independent"]:
                choices[k] = rank_levels(f, **old[k])
                if k == "fit_mmr":
                    choices["cap_fit_mmr"] = rank_levels(
                        f, **{**old[k], "budgets": sizes, "brief": False, "independent": True}
                    )
            choices["same_now"] = model.plan(f, **{**settings["joint"], "weight": 0.0})
            choices["same_fixed"] = model.plan(f, **{**settings["joint"], "adaptive": False})
            choices["same_rewrite"] = model.plan(
                f, **{**settings["joint"], "weight": 0.0, "independent": True}
            )
            choices["cap_rewrite"] = model.plan(f, **{**settings["individual"], "cap": sizes})
        for label, path in choices.items():
            if full:
                paths.append(dict(index=i, id=r["id"], method=label, path=path))
            for j, text in enumerate(render(r["sentences"], path)):
                a, b, c = overlap(tokens(text), refs[j])
                n = len(text.split())
                assert n <= BUDGETS[j]
                if label.startswith("cap_"):
                    assert n <= sizes[j]
                rows.append(
                    dict(
                        id=r["id"],
                        source=r["source"],
                        method=label,
                        level=j,
                        words=n,
                        r1=a,
                        r2=b,
                        rl=c,
                    )
                )
        if i % 20 == 0:
            print(split, i, round(time.perf_counter() - t, 1), flush=True)
    by = {}
    for row in rows:
        by.setdefault(row["method"], []).append([row[k] for k in ["words", "r1", "r2", "rl"]])
    totals = []
    for tag, a in by.items():
        avg = np.mean(np.array(a).reshape(-1, 3, 4), axis=0)
        totals.append(
            dict(
                method=tag,
                macro=avg[:, 3].mean(),
                **{
                    f"{v}_{j}": avg[j, k]
                    for j in range(3)
                    for k, v in enumerate(["words", "r1", "r2", "rl"])
                },
            )
        )
    totals.sort(key=lambda t: -t["macro"])
    write(name, totals)
    if full:
        write(name + "_detail", rows)
        (RESULTS / (name + "_paths.json")).write_bytes(orjson.dumps(paths))
    for t in totals:
        print(t["method"], *[round(t[k], 4) for k in ["macro", "rl_0", "rl_1", "rl_2"]])
    return totals


def tune():
    settings = {}
    for weight, gamma in product([0.0, 0.04, 0.12, 0.25, 0.5], [0.55, 0.65, 0.75, 0.9]):
        for mix in [0.0, 0.3]:
            settings[f"joint_{weight}_{gamma}_{mix}"] = dict(
                weight=weight, gamma=gamma, old_mix=mix
            )
    for gamma in [0.55, 0.65, 0.75, 0.9]:
        for div in [0.0, 0.2, 0.35]:
            settings[f"fixed_{gamma}_{div}"] = dict(
                weight=0.0, gamma=gamma, div=div, adaptive=False
            )
            settings[f"individual_{gamma}_{div}"] = dict(
                weight=0.0, gamma=gamma, div=div, independent=True
            )
    res = score("tune", settings, "joint_select")

    def best(prefix):
        return settings[next(x["method"] for x in res if x["method"].startswith(prefix))]

    policies = dict(
        joint=best("joint_"),
        lookahead=next(settings[x["method"]] for x in res if settings[x["method"]]["weight"] > 0),
        greedy=best("joint_0.0_"),
        fixed=best("fixed_"),
        individual=best("individual_"),
    )
    (OUT / "joint.json").write_text(json.dumps(policies, indent=2) + "\n")


if __name__ == "__main__":
    s = sys.argv[1]
    if s == "tune":
        tune()
    else:
        score(s, json.loads((OUT / "joint.json").read_text()), "joint_" + s, True)

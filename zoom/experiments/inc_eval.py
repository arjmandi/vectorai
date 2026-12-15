"""Model selection uses 76 training-era documents and an additional audit on 94."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson

from src.data import OUT, RESULTS
from src.increments import IncrementReader
from src.overview import BUDGETS, overlap, rank_levels, render, tokens

from .common import write
from .scidata import load
from .zoom_eval import Learned


def score(split, settings, name, full=False):
    model = IncrementReader()
    static = Learned()
    old = json.loads((OUT / "sci_policy.json").read_text())
    previous = {
        k: opts
        for k, opts in old.items()
        if k
        in [
            "linear",
            "fit_mmr",
            "term_flow",
            "lead",
            "title",
            "lexrank",
            "mmr",
            "fill",
            "independent",
        ]
    }
    details = []
    paths = []
    start = time.perf_counter()
    for i, r in enumerate(load(split)):
        f = static(model.prepare(r["sentences"], r["title"]))
        references = [tokens(s) for s in r["targets"]]
        choices = {k: model.select(f, **v) for k, v in settings.items()}
        if full:
            new = choices["increment"]
            assert set(new[0]) <= set(new[1]) <= set(new[2])
            sizes = [int(sum(f["lens"][s])) for s in new]
            for k, opts in previous.items():
                choices[k] = rank_levels(f, **opts)
                choices["cap_" + k] = rank_levels(
                    f, **{**opts, "budgets": sizes, "independent": True, "brief": False}
                )
            # Same coefficients separated from the decision to recompute marginal evidence.
            variant = settings["increment"]
            choices["same_initial"] = model.select(f, **{**variant, "alpha": 0.0})
            choices["same_separate"] = model.select(f, **{**variant, "independent": True})
        for label, path in choices.items():
            if full:
                paths.append(dict(index=i, id=r["id"], method=label, path=path))
            for j, text in enumerate(render(r["sentences"], path)):
                a, b, c = overlap(tokens(text), references[j])
                n = len(text.split())
                assert n <= BUDGETS[j]
                if label.startswith("cap_"):
                    assert n <= sizes[j]
                details.append(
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
            print(split, i, round(time.perf_counter() - start, 1), flush=True)
    by = {}
    for row in details:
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
        write(name + "_detail", details)
        (RESULTS / (name + "_paths.json")).write_bytes(orjson.dumps(paths))
    for t in totals[:9]:
        print(t["method"], *[round(t[k], 4) for k in ["macro", "rl_0", "rl_1", "rl_2"]])
    return totals


def select():
    configs = {}
    for a, g in product([0.0, 0.5, 1.0], [0.45, 0.65, 0.78, 0.9]):
        for weight in [0.0, 0.4]:
            configs[f"{a}_{g}_{weight}"] = dict(alpha=a, power=g, prior_weight=weight)
    for k in [0.5, 0.75, 1]:
        for div in [0.2, 0.45]:
            configs[f"{k}_div{div}"] = dict(alpha=k, power=0.75, mmr=div)
    for g in [0.55, 0.7, 0.85]:
        for ahead in [0.15, 0.3]:
            configs[f"{g}_ahead{ahead}"] = dict(alpha=1.0, power=g, lookahead=ahead)
    res = score("tune", configs, "inc_select")

    def high(tag):
        return configs[next(v["method"] for v in res if configs[v["method"]]["alpha"] == tag)]

    choice = {key: high(v) for key, v in [("static_inc", 0.0), ("increment", 1.0), ("blend", 0.5)]}
    choice["best"] = configs[res[0]["method"]]
    (OUT / "increment_policy.json").write_text(json.dumps(choice, indent=2) + "\n")


if __name__ == "__main__":
    s = sys.argv[1]
    if s == "tune":
        select()
    else:
        score(s, json.loads((OUT / "increment_policy.json").read_text()), "inc_" + s, True)

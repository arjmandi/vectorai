"""Measure nested, single-level and matched-length readers with separate references."""

import json
import sys
import time
from itertools import product

import numpy as np
import orjson
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import OUT, RESULTS
from src.overview import BUDGETS, document_features, overlap, rank_levels, render, tokens

from .common import write
from .scidata import load


class Learned:
    def __init__(self):
        self.sent = [CatBoostRegressor().load_model(str(OUT / f"sci-s{i}.cbm")) for i in range(3)]
        self.word = [CatBoostClassifier().load_model(str(OUT / f"sci-w{i}.cbm")) for i in range(3)]

    def __call__(self, f):
        f["pred"] = np.column_stack([m.predict(f["sent_x"], thread_count=1) for m in self.sent])
        f["salience"] = np.column_stack(
            [m.predict_proba(f["word_x"], thread_count=1)[:, 1] for m in self.word]
        )
        return f


def run(split, settings, name, match=False):
    totals = []
    details = []
    examples = []
    model = Learned()
    start = time.perf_counter()
    for i, r in enumerate(load(split)):
        f = model(document_features(r["sentences"], r["title"]))
        references = [tokens(s) for s in r["targets"]]
        metrics = {}
        for tag, opts in settings.items():
            path = rank_levels(f, **opts)
            text = render(r["sentences"], path)
            lengths = [len(t.split()) for t in text]
            if tag == "flow":
                matched = lengths
                direct = rank_levels(f, **{**opts, "method": "direct"})
                assert path == direct
            if not opts.get("independent", False):
                assert set(path[0]) <= set(path[1]) <= set(path[2])
            assert all(a <= b for a, b in zip(lengths, BUDGETS, strict=True))
            if match:
                examples.append(dict(index=i, id=r["id"], method=tag, path=path))
            metrics[tag] = [
                (*overlap(tokens(t), ref), len(t.split()))
                for t, ref in zip(text, references, strict=True)
            ]
            if match and tag not in ["flow", "independent"]:
                limited = rank_levels(
                    f, **{**opts, "budgets": matched, "brief": False, "independent": True}
                )
                txt = render(r["sentences"], limited)
                metrics["matched_" + tag] = [
                    (*overlap(tokens(t), ref), len(t.split()))
                    for t, ref in zip(txt, references, strict=True)
                ]
        for tag, m in metrics.items():
            for j, (a, b, c, n) in enumerate(m):
                details.append(
                    dict(
                        id=r["id"],
                        source=r["source"],
                        method=tag,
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
    if match:
        write(name + "_detail", details)
        (RESULTS / (name + "_paths.json")).write_bytes(orjson.dumps(examples))
    for t in totals[:8]:
        print(t["method"], *[round(t[k], 4) for k in ["macro", "rl_0", "rl_1", "rl_2"]])
    return totals


def choose():
    grid = {k: dict(method=k) for k in ["lead", "title", "lexrank", "mmr", "fit_mmr"]}
    for g in [0.55, 0.75, 0.9, 1.0, 1.1]:
        for m in [0, 0.25, 0.5, 0.75, 1]:
            for strength in [0.5, 1.0, 2.0] if m < 1 else [1.0]:
                grid[f"f_{g}_{m}_{strength}"] = dict(
                    method="flow", gamma=g, mix=m, strength=strength
                )
    for g, m in product([0.55, 0.75, 0.9, 1.0, 1.1], [0, 0.25, 0.5, 0.75, 1]):
        grid[f"l_{g}_{m}"] = dict(method="linear", gamma=g, mix=m)
    res = run("tune", grid, "sci_select")

    def best(prefix):
        return grid[next(x["method"] for x in res if x["method"].startswith(prefix))]

    f = best("f_")
    settings = {
        "flow": f,
        "independent": {**f, "independent": True},
        "linear": best("l_"),
        "salience": dict(
            method="supervised",
            gamma=next(
                grid[x["method"]]["gamma"]
                for x in res
                if x["method"].startswith("f_") and grid[x["method"]]["mix"] == 1
            ),
        ),
        "term_flow": {**f, "method": "vocab"},
        "fill": {**f, "brief": False},
        **{k: grid[k] for k in ["lead", "title", "lexrank", "mmr", "fit_mmr"]},
    }
    (OUT / "sci_policy.json").write_text(json.dumps(settings, indent=2) + "\n")


def main(split):
    if split == "tune":
        choose()
    else:
        run(split, json.loads((OUT / "sci_policy.json").read_text()), "sci_" + split, True)


if __name__ == "__main__":
    main(*sys.argv[1:])

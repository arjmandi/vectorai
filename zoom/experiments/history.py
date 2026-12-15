"""The empirical price of keeping previous sentences visible under a fixed source-word budget."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.folding import History
from src.views import Potential

from .common import bootstrap, write
from .path_eval import measurement
from .potential_eval import utility
from .potential_fit import rewards
from .scidata import load


def alternatives(graph, f, net, direct, selected, reference=None):
    memory = History(graph.vertices, f["lens"])
    sc = memory.utility(net)

    def strictly(weights):
        idx = graph.choose(weights)
        return graph.read(idx)

    def infer(scores, cap=None, pin=False, allowance=None):
        d = memory.choose(scores, cap, pin, allowance)
        return graph.read(d.index)

    paths = {
        "nested": strictly(utility(net, direct, **selected["nested"])),
        "same_nested": strictly(net),
        "free": infer(sc),
        "free224": infer(sc, 224),
        "pin": infer(sc, pin=True),
        "pin224": infer(sc, 224, True),
    }
    exact = int(sum(f["lens"][paths["same_nested"][-1]]))
    paths["matched"] = infer(sc, exact)
    paths["matched_pin"] = infer(sc, exact, True)
    for eps in [0, 0.003, 0.009, 0.015, 0.03, 0.06]:
        paths[f"fold{eps}"] = infer(sc, 224, False, eps)
    if reference is not None:
        y = [rewards(f["seq"], s, t) for s, t in zip(graph.vertices, reference, strict=True)]
        q = memory.utility(y)
        paths["oracle_nested"] = strictly(y)
        paths["oracle_free"] = infer(q)
        paths["oracle224"] = infer(q, 224)
        paths["oracle_pin224"] = infer(q, 224, True)
        paths["oracle_matched"] = infer(q, exact)
    return paths


def assess():
    start = time.perf_counter()
    m = Potential()
    settings = json.loads((OUT / "views.json").read_text())
    rows = []
    for split in ["icml", "neurips"]:
        for i, r in enumerate(load("views_" + split)):
            g, f = m.compile(r["sentences"], r["title"])
            net, direct = m.estimate(g, f)
            paths = alternatives(g, f, net, direct, settings, r["targets"])
            vals = {}
            for name, path in paths.items():
                y = measurement(r, f, path)
                if name not in ("free", "pin", "oracle_free"):
                    assert y["unique"] <= 224
                if "pin" in name:
                    assert set(path[0]) <= set(path[1]) & set(path[2])
                vals[name] = y
                rows.append(dict(id=r["id"], source=r["source"], method=name, venue=split, **y))
            assert vals["matched"]["unique"] <= vals["same_nested"]["unique"]
            assert vals["oracle_nested"]["macro"] <= vals["oracle_pin224"]["macro"] + 1.0e-6
            assert vals["oracle_pin224"]["macro"] <= vals["oracle224"]["macro"] + 1.0e-6
            assert vals["oracle224"]["macro"] <= vals["oracle_free"]["macro"] + 1.0e-6
            if (i + 1) % 64 == 0:
                print(split, i + 1, round(time.perf_counter() - start, 1), flush=True)
    write("history_detail", rows)


def aggregate(name="history"):
    d = pd.read_csv(RESULTS / (name + "_detail.csv"))
    means = []
    diff = []
    for src in ["all", "llm_generated", "rule_validated"]:
        x = d if src == "all" else d[d.source == src]
        arms = {m: q.sort_values("id") for m, q in x.groupby("method", sort=False)}
        n = len(arms["nested"])
        for method, r in arms.items():
            assert np.array_equal(r.id.values, arms["nested"].id.values)
            means.append(
                dict(source=src, method=method, n=n, **r.mean(numeric_only=True).to_dict())
            )
        for winner in ["same_nested", "free224", "pin224", "fold0.009", "oracle_nested"]:
            for control in [
                "nested",
                "free",
                "same_nested",
                "free224",
                "matched",
                "pin224",
                "oracle_free",
                "oracle224",
            ]:
                if winner == control or winner.startswith("oracle") != control.startswith("oracle"):
                    continue
                a, b = arms[winner], arms[control]
                for k in ["macro", "unique", "lost_words"]:
                    delta, lo, hi = bootstrap(a[k].values - b[k].values, np.arange(n), n=2500)
                    diff.append(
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
    write(name, means)
    write(name + "_diff", diff)
    for r in means:
        if r["source"] == "all":
            print(
                r["method"],
                round(r["macro"], 5),
                round(r["unique"], 3),
                round(r["lost_words"], 3),
                flush=True,
            )


if __name__ == "__main__":
    if "tables" not in sys.argv:
        assess()
    aggregate()

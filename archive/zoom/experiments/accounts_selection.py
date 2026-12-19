"""Lock all selectors on development. The writer emits both views for every input."""

import argparse
import json
import time
from itertools import product

import numpy as np

from src.data import OUT
from src.editing import Editor

from .accounts_data import CAPS, HOME, books, refs
from .accounts_metrics import normalize, rouge
from .common import write


def editors(split, docs):
    with np.load(HOME / f"pred-{split}.npz") as f:
        ptr, y = f["ptr"], f["yhat"]
    assert np.array_equal(np.diff(ptr), [len(d.words) for d in docs])
    for i, doc in enumerate(docs):
        yield Editor(doc.words, y[ptr[i] : ptr[i + 1]], CAPS)


def grid():
    yield "front", dict(kind="front")
    yield "lead", dict(kind="lead")
    for mix, edge, scale in product([0.05, 0.3, 0.6, 1.0], [0.0, 0.6, 1.6], [0.6, 1.0, 1.6]):
        args = dict(mix=mix, edge=edge, scale=scale)
        for w in [0.0, 0.25, 0.5, 1.0]:
            yield "single", dict(kind="single", weight=w, **args)
        for kind in ["anchor", "hierarchy", "independent", "greedy", "lock", "free"]:
            yield kind, dict(kind=kind, **args)
        for mode in ["shuffle", "marginal"]:
            if not edge:
                continue
            yield mode, dict(kind="hierarchy", link=mode, **args)
        if edge == 0:
            yield "no_link", dict(kind="hierarchy", **args)
        for weight in [0.5, 1.0, 1.6]:
            yield "joint", dict(kind="joint", weight=weight, **args)


def select():
    configs = list(grid())
    docs = books("dev")
    target = refs("dev")
    scores = []
    started = time.perf_counter()
    for i, (doc, editor) in enumerate(zip(docs, editors("dev", docs), strict=True)):
        r = [normalize(t) for t in target[i]]
        cache = [{}, {}]
        values = []
        for _, cfg in configs:
            path = editor.path(**cfg)
            score = []
            for j, ids in enumerate(path):
                if ids not in cache[j]:
                    rendered = [x for k in ids for x in doc.norm[k]]
                    cache[j][ids] = rouge(rendered, r[j]) if r[j] else np.nan
                score.append(cache[j][ids])
            values.append(score)
        scores.append(values)
        if (i + 1) % 50 == 0:
            print("dev", i + 1, len(configs), round(time.perf_counter() - started, 2), flush=True)
    stats = np.asarray(scores)
    all_avg = np.nanmean(stats, 0)
    paired = np.nanmean(stats.mean(2), 0)
    criterion = all_avg.mean(1)
    report = []
    for i, (group, cfg) in enumerate(configs):
        report.append(
            dict(
                family=group,
                options=json.dumps(cfg, sort_keys=True),
                tiny=all_avg[i, 0],
                short=all_avg[i, 1],
                both=paired[i],
                objective=criterion[i],
            )
        )
    write("accounts_grid", report)
    groups = sorted({z[0] for z in configs})
    selected = {}
    for group in groups:
        rows = [i for i, v in enumerate(configs) if v[0] == group]
        best = max(rows, key=lambda a: criterion[a])
        selected[group] = configs[best][1]
        print(
            group,
            round(criterion[best], 5),
            *[round(x, 5) for x in all_avg[best]],
            configs[best][1],
            flush=True,
        )
    for code in ["single", "hierarchy", "joint"]:
        for ref in ["shuffle", "marginal", "none"]:
            selected[code + "_" + ref] = {**selected[code], "link": ref}
    for ref in ["free", "greedy", "hierarchy", "independent"]:
        selected["same_" + ref] = {**selected["joint"], "kind": ref}
    selected["once"] = {**selected["joint"], "limit": 1}
    selected["unweighted"] = {**selected["joint"], "weight": 1.0}
    selected["free_levels"] = {
        f"level{j}": configs[
            max(
                (
                    i
                    for i, x in enumerate(configs)
                    if x[0] in {"free", "independent", "front", "lead", "lock"}
                ),
                key=lambda a: all_avg[a, j],
            )
        ][1]
        for j in range(2)
    }
    (OUT / "accounts.json").write_text(json.dumps(selected, indent=2) + "\n")


def plans(editor, rules):
    out = {}
    for k, cfg in rules.items():
        if k == "free_levels":
            out[k] = tuple(editor.path(**cfg[f"level{j}"])[j] for j in range(2))
        else:
            out[k] = editor.path(**cfg)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.parse_args()
    select()

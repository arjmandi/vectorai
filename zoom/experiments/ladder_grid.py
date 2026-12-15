"""Development-only comparison of common and calibrated excerpt readers."""

import argparse
import itertools
import json
import time
from dataclasses import asdict, replace

import numpy as np

from src.data import OUT
from src.ladder import Aim, Lens, evaluate, plan
from src.overview import BUDGETS

from .common import write
from .ladder_data import VALID
from .ladder_views import LEVELS, collect, setup, sheets

ARMS = "soft hard shap near rich context attention effect rich_hard rich_shap rich_near pool flow scramble".split()
SCHEME = ("free", "ascend", "center", "descend", "plan")


def votes(sheet, paths):
    return {k: [sheet.quick(j, v) for j, v in enumerate(p)] for k, p in paths.items()}


def survey(papers, preds, name, lens):
    start = time.perf_counter()
    outcomes = {k: [] for k in SCHEME}
    f = {k: [] for k in SCHEME}
    length = {k: [] for k in SCHEME}
    for doc, x in zip(papers, preds, strict=True):
        goals = lens.goals(doc.group, x)
        path, trace = plan(goals)
        paths = {s: path if s == "plan" else trace[s] for s in SCHEME}
        for k, r in votes(doc, paths).items():
            outcomes[k].append(r)
            length[k].append(list(map(len, paths[k])))
            f[k].append(evaluate(goals, paths[k]))
    results = []
    for k in SCHEME:
        scores = np.mean(outcomes[k], axis=0)
        row = dict(
            model=name,
            mode=k,
            n=len(papers),
            seconds_all=time.perf_counter() - start,
            macro=np.mean(scores),
            **dict(zip(LEVELS, scores, strict=True)),
            **{f"len{j}": v for j, v in enumerate(np.mean(length[k], axis=0))},
            **{f"obj{j}": v for j, v in enumerate(np.mean(f[k], axis=0))},
        )
        print(name, k, *np.round([row["macro"], *scores], 5), flush=True)
        results.append(row)
    return results


def profile(j, lens):
    cfg = lens.aims[j]
    factors = [
        (
            "target",
            [
                (9, 55, 90),
                (13, 74, 130),
                (17, 92, 155),
                (24, 137, 225),
                (31, 163, 275),
                (40, 204, 330),
            ],
        ),
        ("runs", [(1, 4, 8), (3, 8, 14), (4, 10, 18)]),
        ("fee", [0.0, 0.015, 0.1, 0.2, 0.4]),
        ("focus", [0.0, 1.0]),
        ("mention", [0.0, 0.01, 0.08, 0.2, 0.5]),
        ("pair", [0.0, 0.08, 0.55, 1.0, 2.0]),
        ("least", [4, 7, 10]),
    ]
    yield cfg
    for field, items in factors:
        for v in items:
            yield replace(cfg, **{field: v[j] if isinstance(v, tuple) else v})
    for a, b, c in itertools.product((0.0, 0.13), (0.0, 1.0), (0.0, 1.0)):
        yield replace(cfg, mention=a, pair=b, focus=c)


def optimize(papers, preds, j, config):
    s = []
    lengths = []
    runs = []
    for doc, x in zip(papers, preds, strict=True):
        g = doc.group.level(x[:, j], config, BUDGETS[j])
        p = g.solve()
        s.append(doc.quick(j, p))
        lengths.append(len(p))
        runs.append(int(bool(p)) + np.sum(np.diff(p) > 1))
    return dict(score=np.mean(s), words=np.mean(lengths), intervals=np.mean(runs))


def grid(papers, preds, name, lens):
    chosen = []
    rows = []
    t = time.perf_counter()
    for j in range(3):
        start = len(rows)
        cfgs = list(dict.fromkeys(profile(j, lens)))
        for k, cfg in enumerate(cfgs):
            res = optimize(papers, preds, j, cfg)
            rows.append(dict(model=name, level=j, id=k, **asdict(cfg), **res))
        best = int(np.argmax([r["score"] for r in rows[start:]]))
        chosen.append(cfgs[best])
        print(
            name,
            j,
            best,
            round(rows[start + best]["score"], 6),
            round(time.perf_counter() - t, 2),
            flush=True,
        )
    # Any minimum-length conflicts are settled in favor of the longest
    # permissible minimum at each lower resolution.
    aims = []
    for j, a in enumerate(chosen):
        aims.append(
            replace(
                a, least=max(q.least for q in chosen[j:]), runs=max(q.runs for q in chosen[: j + 1])
            )
        )
    best = Lens(tuple(aims))
    (OUT / f"ladder-{name}.json").write_text(json.dumps(asdict(best), indent=2) + "\n")
    return rows, best


def load_config(name):
    x = json.loads((OUT / f"ladder-{name}.json").read_text())
    return parse(x)


def parse(x):
    return Lens(tuple(Aim(**f) for f in x["aims"]), x["future"])


def run(arms, jobs):
    papers = [doc for part in VALID for doc in sheets(part)]
    for name in arms:
        preds = collect(VALID, name)
        if "common" in jobs:
            write("ladder_common_" + name, survey(papers, preds, name, setup()))
        if "grid" in jobs:
            log, chosen = grid(papers, preds, name, setup())
            write("ladder_grid_" + name, log)
            write("ladder_tuned_" + name, survey(papers, preds, name, chosen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=ARMS)
    p.add_argument("--jobs", nargs="+", choices=["grid", "common"], default=["common", "grid"])
    a = p.parse_args()
    run(a.models, a.jobs)

"""Reproduce the scores and compare against a new static upper envelope on every draw."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.crest import ensure
from src.horizon_stats import buy, draw, hull
from src.velocity_store import check_seals

from .horizon_replay import check

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results"
PRIMARY = ("path_teacher:teacher", "path_human:human", "path_human:half")
AXES = {"same": "n", "correct": "n", "hard": "difficult"}
NATIVE = "full_stop_36_0"
DRAW = 5000
SEED = 38173


def path(k):
    return FOLDER / ("council_" + k + ".csv")


def read(k):
    with path(k).open() as f:
        return list(csv.DictReader(f))


def samples(blocks, total, draws=DRAW):
    names = sorted(blocks)
    weights = draw(total, draws, SEED)
    values = {}
    for k in (
        "ops",
        "n",
        "difficult",
        "same",
        "correct",
        "hard",
        "fixed",
        "lost",
        "layers",
        "exits",
    ):
        x = np.array([[int(t[k]) for t in blocks[v]] for v in names], np.int64)
        ensure(x.shape == (len(names), total) and x.min() >= 0 and int(x.max()) * total < 2**63)
        values[k] = (
            weights @ x.T
            if k in ("ops", "n", "difficult", "same", "correct", "hard")
            else x.sum(axis=1)[None]
        )
    for k in ("n", "difficult"):
        ensure((values[k] == values[k][:, :1]).all() and values[k].min() > 0)
    return {v: {k: a[:, i] for k, a in values.items()} for i, v in enumerate(names)}


def band(t):
    ensure(len(t) > 1 and np.isfinite(t).all())
    a, b = np.quantile(t[1:], [0.025, 0.975])
    return dict(estimate=t[0], lo=a, hi=b)


def fixed_competition(static, active, primary, axis, sample):
    """Match the best fixed policies in expectation at or below each current work bill."""
    size = AXES[axis]
    costs = np.column_stack([sample[n]["ops"] for n in static]).tolist()
    success = np.column_stack([sample[n][axis] for n in static]).tolist()
    opt = {}
    ratios = defaultdict(list)
    for i, (c, y) in enumerate(zip(costs, success, strict=True)):
        curve = hull(zip(c, y, static, strict=True))
        for k in primary if i else active:
            t = sample[k]
            result = buy(curve, int(t["ops"][i]))
            if i == 0:
                opt[k] = result
            ratios[k].append(result.success / t[size][i])
    return opt, {k: np.array(v) for k, v in ratios.items()}


def load():
    groups = defaultdict(list)
    for r in read("test_books"):
        name = r["method"]
        if r["goal"] != "static":
            name += ":" + r["goal"]
        ensure(int(r["article"]) == len(groups[name]))
        groups[name].append(r)
    ensure(len(groups) == 156 and all(len(v) == 86 for v in groups.values()))
    static = sorted(k for k in groups if ":" not in k)
    active = sorted(k for k in groups if ":" in k)
    ensure(len(static) == 114 and len(active) == 42)
    return groups, static, active


def run(draws=DRAW):
    choice = json.loads((FOLDER / "council_choice.json").read_text())
    groups, static, active = load()
    sample = samples(groups, 86, draws)
    base = sample[NATIVE]
    ensure(
        base["n"][0] == 1552 and base["difficult"][0] == 873 and base["ops"][0] == 740660015202304
    )
    summary = []
    for k in static + active:
        raw = {field: int(v[0]) for field, v in sample[k].items()}
        method, _, g = k.partition(":")
        n = raw["n"]
        ensure(raw["correct"] - base["correct"][0] == raw["fixed"] - raw["lost"])
        choose = choice["selected"].get(g) == method
        teacher = 100 * (n - raw["same"]) <= n
        human = (int(base["correct"][0]) - raw["correct"]) * 100 <= n and (
            int(base["hard"][0]) - raw["hard"]
        ) * 100 <= raw["difficult"]
        half = 2 * raw["ops"] <= base["ops"][0]
        summary.append(
            dict(
                method=method,
                goal=g or "static",
                primary=int(k in PRIMARY),
                selected=int(choose),
                **raw,
                mean_depth=raw["layers"] / n,
                accuracy=raw["correct"] / n,
                difficult_accuracy=raw["hard"] / raw["difficult"],
                agreement=raw["same"] / n,
                speed=base["ops"][0] / raw["ops"],
                teacher_pass=int(teacher),
                human_pass=int(human),
                half_pass=int(half),
            )
        )
    battles = []
    effects = []
    for axis, denom in AXES.items():
        winner, score = fixed_competition(static, active, PRIMARY, axis, sample)
        for k in active:
            method, goal = k.split(":")
            own = sample[k][axis] / sample[k][denom]
            other = score[k]
            z = winner[k]
            battles.append(
                dict(
                    method=method,
                    goal=goal,
                    axis=axis,
                    observed=own[0],
                    fixed=other[0],
                    points=100 * (own[0] - other[0]),
                    left=z.left,
                    right=z.right,
                    weight=z.weight,
                )
            )
            if k not in PRIMARY:
                continue
            alternatives = {"fixed": other, "native": base[axis] / base[denom]}
            for control in ("change", "average", "level_" + method[5:], "local_" + method[5:]):
                s = sample[control + ":" + goal]
                alternatives[control] = s[axis] / s[denom]
            for label, y in alternatives.items():
                effects.append(
                    dict(
                        method=method,
                        goal=goal,
                        axis=axis,
                        other=label,
                        draws=draws,
                        **band(100 * (own - y)),
                    )
                )
    speed = [
        dict(
            method=k.split(":")[0],
            goal=k.split(":")[1],
            draws=draws,
            **band(base["ops"] / sample[k]["ops"]),
        )
        for k in PRIMARY
    ]
    return dict(summary=summary, fixed=battles, effects=effects, ratios=speed)


def check_run(export):
    check_seals(
        "COUNCIL-PLAN",
        "COUNCIL-ANALYSIS",
        "COUNCIL-DEPLOY",
        "COUNCIL-CHOICE",
        "COUNCIL-OBSERVATIONS",
        "HORIZON-GRADE-CODE",
        "HORIZON-REPLAY",
    )
    for k, v in run().items():
        tag = "test_" + k
        if export:
            with path(tag).open("x", newline="") as s:
                w = csv.DictWriter(s, fieldnames=v[0].keys())
                w.writeheader()
                w.writerows(v)
        for a, b in zip(read(tag), v, strict=True):
            check(a, b, True)
        print(k, len(v), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    check_run(bool(sys.argv[1:]))

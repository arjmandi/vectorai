"""Freeze a check-selected policy and assess answer quality, evidence, work and coverage."""

import argparse
import json

import numpy as np
from scipy.optimize import linprog

from src.data import OUT, RESULTS
from src.selective import ACTIONS

from .challenge import Panel
from .common import bootstrap, write
from .selective_read import FAMILY, METRICS, TOL, Paths, choice, direct_cost, schedule
from .slim_eval import CANDIDATES, small

ALL = ["pointer", *CANDIDATES]
MODES = ("rule", "confidence", *FAMILY)


def settings_path(name):
    return OUT / (name + ".json")


def select(name, models):
    chosen = {}
    menus = {t: json.loads(choice(t).read_bytes()) for m in models for t, c in schedule(m)}
    selected = []
    for group in ("all", "pointer", "direct", "location"):
        for family in MODES:
            for eps in TOL:
                key = f"{family}_{eps:g}"
                options = []
                for tag, items in menus.items():
                    spec = items[key]
                    if not (group == "all" or group == tag or "_" + group + "_" in tag):
                        continue
                    options.append((tag, spec))
                if not options:
                    continue
                good = [z for z in options if z[1]["qualified"]]
                if good:
                    tag, spec = min(
                        good,
                        key=lambda z: (z[1]["validation"]["price"], -z[1]["validation"]["gap"]),
                    )
                else:
                    tag, spec = max(options, key=lambda z: z[1]["validation"]["gap"])
                title = f"{group}_{key}"
                chosen[title] = dict(tag=tag, **spec)
                selected.append(
                    dict(
                        method=title,
                        group=group,
                        tolerance=eps,
                        qualified=int(spec["qualified"]),
                        **spec["validation"],
                    )
                )
    write(name + "_chosen", selected)
    settings_path(name).write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    print("Selected", len(chosen), len({z["tag"] for z in chosen.values()}), flush=True)


def extras(panel):
    control = {}
    for name, y in panel.baseline().items():
        if name not in (
            "fixed1",
            "fixed2",
            "fixed4",
            "fixed8",
            "two-1.5",
            "two-1.7",
            "dual-1.5",
            "dual-1.7",
            "direct_0.015",
            "mixed_0.015",
            "prior_0.0",
            "only",
        ):
            continue
        preview = y[:, 6]
        gate = 0.0 if name in panel.base else 0.08
        control[name] = np.column_stack(
            [y[:, :6], np.zeros((len(y), 2)), preview, direct_cost(y[:, 4], y[:, 5]) + gate]
        )
    return control


def score(tag, name, records, t, actions=None):
    rows = []
    for key, v in records.items():
        late = t.hit[:, 4:].any(1)
        high = np.quantile(v[:, 9], 0.95)
        rows.append(
            dict(
                method=key,
                tag=tag,
                n=len(v),
                **dict(zip(METRICS, v.mean(0), strict=True)),
                p95=high,
                late=int(late.sum()),
                late_hit=v[late, 2].mean(),
                late_f1=v[late, 1].mean(),
                **{
                    "route_" + a: int((actions[key] == j).sum()) if actions is not None else -1
                    for j, a in enumerate(ACTIONS)
                },
            )
        )
    return rows


def frontier(points, minimum_f1, minimum_hit):
    grid = np.array([[z["f1"], z["hit"], z["price"]] for z in points])
    result = linprog(
        grid[:, -1],
        A_ub=-grid[:, :2].T,
        b_ub=[-minimum_f1, -minimum_hit],
        A_eq=np.ones((1, len(points))),
        b_eq=[1.0],
        bounds=(0.0, None),
        method="highs",
    )
    if result.status == 2:
        return np.nan, ""
    if not result.success:
        raise ArithmeticError(result.message)
    return float(result.fun), " + ".join(
        f"{weight:.5f} × {z['method']}"
        for z, weight in zip(points, result.x, strict=True)
        if weight > 1.0e-7
    )


def audit(name, split, models):
    main = json.loads(settings_path(name).read_bytes())
    panel = Panel(split, "main")
    t = panel.t
    controls = extras(panel)
    out = score("earlier", "earlier", controls, t)
    static = []
    for k in (1, 2, 4, 8):
        point = controls["fixed" + str(k)].mean(0)
        static.append(dict(method="reference" + str(k), **dict(zip(METRICS, point, strict=True))))
    raw = controls.copy()
    for model in models:
        readouts = None if model == "pointer" else small(panel, model)
        for tag, cfg in schedule(model):
            paths = Paths(panel, cfg, readouts)
            selected = [(k, v) for k, v in main.items() if v["tag"] == tag]
            if selected:
                paths.predict(tag)
                trials = {}
                actions = {}
                for label, spec in selected:
                    assert cfg == spec["main"]
                    decision = paths.actions(spec["decision"])
                    trials[label] = paths.outcomes(decision, check=True)
                    actions[label] = decision
                out.extend(score(tag, name, trials, t, actions))
                raw.update(trials)
            for i, key in enumerate(ACTIONS[:5]):
                val = paths.metrics(np.full(len(t.i), i, int))
                static.append(
                    dict(method=tag + " / " + key, **dict(zip(METRICS, val, strict=True)))
                )
        print(split, model, len(raw), flush=True)
    tag = f"{name}_{split}"
    write(tag, out)
    write(tag + "_fixed", static)
    np.savez_compressed(
        RESULTS / (tag + ".npz"),
        rows=t.rows,
        **{k: v.astype("f") for k, v in raw.items() if k.startswith("all_") or k in controls},
    )
    baselines = ("fixed8", "direct_0.015", "mixed_0.015", "prior_0.0")
    checks = []
    summary = []
    for eps in TOL:
        key = f"all_adaptive_{eps:g}"
        reference = raw["fixed8"].mean(0)
        target = raw[key].mean(0)
        for kind, gates in (("vs_reference", reference), ("vs_policy", target)):
            delta = eps if kind == "vs_reference" else 0.0
            cost, composition = frontier(static, gates[1] - delta, gates[2] - delta)
            summary.append(
                dict(
                    method=key,
                    comparison=kind,
                    target_f1=gates[1] - delta,
                    target_hit=gates[2] - delta,
                    f1=target[1],
                    hit=target[2],
                    price=target[-1],
                    control=cost,
                    ratio=cost / target[-1],
                    mixture=composition,
                )
            )
        alternatives = [f"all_{mode}_{eps:g}" for mode in MODES if mode != "adaptive"]
        for base in [*baselines, *alternatives]:
            rec = dict(
                method=key,
                base=base,
                n=len(t.i),
                ratio=raw[base][:, 9].mean() / raw[key][:, 9].mean(),
            )
            for j in (1, 2, 3, 9):
                diff, lo, hi = bootstrap(raw[key][:, j] - raw[base][:, j], t.cluster)
                rec.update(
                    {
                        METRICS[j] + u: v
                        for u, v in zip(("_diff", "_lo", "_hi"), (diff, lo, hi), strict=True)
                    }
                )
            checks.append(rec)
    write(tag + "_comparison", checks)
    write(tag + "_mixture", summary)
    print(
        tag,
        [
            (k, round(v[:, 1].mean(), 4), round(v[:, 2].mean(), 4), round(v[:, 9].mean(), 3))
            for k, v in raw.items()
            if k in ("fixed8", "direct_0.015") or k.startswith("all_adaptive_")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=("select", "test", "adv", "check"))
    p.add_argument("--models", nargs="+", default=ALL)
    p.add_argument("--name", default="preview")
    a = p.parse_args()
    for task in a.jobs:
        if task == "select":
            select(a.name, a.models)
        else:
            audit(a.name, task, a.models)

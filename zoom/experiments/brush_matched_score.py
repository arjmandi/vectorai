"""Paired effects of derivative supervision, conditional on seeds and conditional on tasks."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.brush import PROBE, Artist
from src.data import RESULTS

from .access_eval import load
from .brush_labels import CACHE
from .brush_pair import ARMS, NEW, OUT, PAIRS
from .common import write
from .forum_cases import Grade, Input
from .forum_index import TEST
from .gradient_mesh import purchase


def by_name(models, inputs, name, key):
    """The prior model has already been fit on three other communities."""
    with np.load(CACHE / f"{name}.npz") as f:
        p, g, y = f["p"], f["probe"], f["y"]
    panel = "forums" if name in TEST else name
    if panel == "forums":
        net, policy = inputs
        x = Input.read(name)
        grade = Grade.read(x, release_test=True)
        stage = net.stage(x.ids, x.positions, x.bcost)
        np.testing.assert_allclose(stage.p, p, rtol=0.0, atol=1e-13)
        paid, order = purchase(stage, x, policy, y)
    records = []
    for model, seed in key:
        t = clock()
        field = models[model, seed].draw(p)
        w = field.integral()
        elapsed = clock() - t
        probe = field.gradient(PROBE)
        rate = abs(probe - g)
        delta = abs(w - y)
        drift = abs(w.sum(1) - y.sum(1))
        z = dict(
            panel=panel,
            task=name,
            model=model,
            seed=seed,
            n=len(p),
            seconds=elapsed,
            mae=delta.mean(),
            maximum=delta.max(),
            eff_mae=drift.mean(),
            eff_max=drift.max(),
            path_mae=rate.mean(),
            path_max=rate.max(),
            top_changes=(y.argmax(-1) != w.argmax(-1)).sum(),
        )
        if panel == "forums":
            opened, o = purchase(stage, x, policy, w)
            q = grade.evaluate(o[:, None, :])[:, 0, 0]
            z.update(
                changes=(opened != paid).any(-1).sum(),
                winners=(o[:, 0] != order[:, 0]).sum(),
                ndcg10=q.mean(),
                tokens=(opened * stage.fee).mean(0).sum(),
                calls=opened.sum(1).mean(),
            )
        else:
            z.update(dict.fromkeys(["changes", "winners", "ndcg10", "tokens", "calls"], np.nan))
        records.append(z)
    return records


def aggregate(df, chosen):
    rows = []
    for (name, model, seed), x in df.groupby(["panel", "model", "seed"]):
        z = dict(panel=name, model=model, seed=seed, selected=chosen[model] == seed)
        for k in ("mae", "path_mae", "eff_mae"):
            z[k] = np.average(x[k], weights=x.n)
        for k in ("maximum", "eff_max", "path_max"):
            z[k] = x[k].max()
        for k in ("n", "seconds", "top_changes", "changes", "winners"):
            z[k] = x[k].sum(min_count=1)
        for k in ("ndcg10", "calls", "tokens"):
            z[k] = x[k].mean()
        rows.append(z)
    return rows


def statistics(x, base, metric, w, kind, panel, key, alt="average"):
    a, b = x.to_numpy(), base.to_numpy()
    np.testing.assert_array_equal(x.index, base.index)
    assert a.shape == b.shape == (w.shape[1],) and np.isfinite(a + b).all()
    # Positive means the derivative model did better.
    diff = a - b if metric == "ndcg10" else b - a
    low, high = np.quantile((w @ diff) / len(a), [0.025, 0.975])
    return dict(
        panel=panel,
        units=kind,
        method=key,
        base=alt,
        metric=metric,
        n=len(a),
        derivative=a.mean(),
        competitor=b.mean(),
        advantage=diff.mean(),
        lo=low,
        hi=high,
        favorable=int((diff > 0).sum()),
        sd=diff.std(ddof=1),
    )


def draws(count, seed):
    return np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), size=5000)


def inference(df, s, chosen):
    rows = []
    seeds = draws(len(PAIRS), 1903)
    for panel, v in s.groupby("panel"):
        fields = ["mae", "path_mae", "maximum", "eff_max", "seconds"]
        if panel == "forums":
            fields += ["ndcg10", "winners", "changes"]
        for metric in fields:
            z = v.pivot(index="seed", columns="model", values=metric)
            rows.append(statistics(z.derivative, z.average, metric, seeds, "seed", panel, "all"))
    weights = draws(len(TEST), 1907)
    v = df[df.panel == "forums"].copy()
    old = pd.read_csv(RESULTS / "brush_tasks.csv").query("panel=='forums'")
    v["selected"] = v.model.map(chosen) == v.seed
    for metric in ["ndcg10", "mae"]:
        for name, f in [("selected", v[v.selected]), ("all", v)]:
            p = f.groupby(["task", "model"])[metric].mean().unstack()
            rows.append(
                statistics(p.derivative, p.average, metric, weights, "community", "forums", name)
            )
            for alt in ["mean", "integral", "isolated", "field", "short", "gauss16"]:
                values = old[old.method == alt].set_index("task").loc[p.index, metric]
                rows.append(
                    statistics(
                        p.derivative, values, metric, weights, "community", "forums", name, alt
                    )
                )
    return rows


def run():
    winners = json.loads((OUT / "winners.json").read_text())
    models = {
        (arm, seed): Artist.load("field", OUT / f"{arm}-{seed}.npz")
        for i, seed in enumerate(PAIRS)
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1])
    }
    net, roles = load()
    rows = []
    for j, name in enumerate((*TEST, "ordinary", "adverse", *NEW)):
        keys = list(models)
        if j % 2:
            keys.reverse()
        records = by_name(models, (net, roles["gradient"]), name, keys)
        rows.extend(records)
        print(name, len(records), sum(item["n"] for item in records), flush=True)
    df = pd.DataFrame(rows)
    out = aggregate(df, winners)
    trial = inference(df, pd.DataFrame(out), winners)
    write("brush_matched_tasks", rows)
    write("brush_matched", out)
    write("brush_matched_diff", trial)
    print(winners, flush=True)


if __name__ == "__main__":
    run()

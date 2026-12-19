"""Does total correction improve the integrals and the choices they control?"""

import sys

import numpy as np
import pandas as pd

from src.brush import PROBE, Drawing
from src.conserve import ScalarGrid
from src.nano_order import NAMES

from .access_eval import load as access
from .common import write
from .conserve_data import NEW, load, read, readers, truth
from .forum_cases import Grade, Input
from .forum_index import TEST
from .gradient_mesh import purchase

TOL = 1e-10
PRIMARY = "field_full"
OTHERS = ["exact", "field", "prior", "prior_full", "integral", "integral_full", "initial_full"]


def metric(v, y, base, law):
    err = v - y
    norms = (err**2).sum(1)
    old = ((base - y) ** 2).sum(1)
    regret = norms - old
    dist2 = ((v - base) ** 2).sum(1)
    total = np.abs(v.sum(1) - law.total)
    idx = np.arange(len(y))
    top = v.argmax(1)
    loss = y.max(1) - y[idx, top]
    return dict(
        mae=np.mean(abs(err)),
        max_abs=np.max(abs(err)),
        rmse=np.sqrt(np.mean(err**2)),
        eff_max=np.max(total),
        eff_mae=np.mean(total),
        increase_max=np.max(regret),
        worse_rows=(regret > 1e-12).sum(),
        better_rows=(regret < -1e-12).sum(),
        variational_max=np.max(regret + dist2),
        worse_coordinates=(np.abs(err) > np.abs(base - y) + 1e-12).sum(),
        worse_sup=(np.max(abs(err), axis=1) > np.max(abs(base - y), axis=1) + 1e-12).sum(),
        outside=np.sum((v < -TOL) | (v > law.cap + TOL)),
        top_tiebroken=(top != y.argmax(1)).sum(),
        top_losses=(loss > 1e-12).sum(),
        regret=loss.mean(),
    )


def grade_curve(obj, d, law, target):
    slope = obj.gradient(PROBE)
    gain = obj.trajectory(PROBE)
    rates = obj.rates
    v = d["other"] - d["v"][:, [0]]
    total = abs(gain.sum(2) - v)
    return dict(
        field_mae=np.mean(abs(slope - d["probe"])),
        field_rmse=np.sqrt(np.mean((slope - d["probe"]) ** 2)),
        field_max=np.max(abs(slope - d["probe"])),
        trajectory_mae=total.mean(),
        trajectory_max=total.max(),
        trajectory_rmse=np.sqrt(np.mean(total**2)),
        price_max=np.max(abs(obj.integral() - target)),
        opening_max=np.max(abs(rates[:, :, 0] - law.initial)),
        cap_max=np.max(np.maximum(-rates, rates - law.cap[:, :, None]).clip(0)),
    )


def audit(task, d, models, a, b):
    p = d["p"]
    field, direct, rate = models
    law = ScalarGrid(32, a, b).constraints(p)
    np.testing.assert_allclose(law.initial, d["g"][:, 0], rtol=0, atol=TOL)
    np.testing.assert_allclose(law.total, d["v"][:, -1] - d["v"][:, 0], rtol=0, atol=TOL)
    y = d["y"]
    np.testing.assert_allclose(law.total, y.sum(1), atol=TOL, rtol=0)
    panel = "forums" if task in TEST else task
    values = {}
    detail = []
    curves = []
    candidates = dict(
        field=field.draw(p),
        integral=direct.draw(p),
        prior=Drawing(p[:, :-1, None] * rate),
        initial=Drawing(law.initial[:, :, None]),
        exact=Drawing(y[..., None]),
    )
    for name, obj in candidates.items():
        src = obj.integral()
        variants = {name: src}
        if name != "exact":
            for mode in ("full", "offset", "box", "sum_box", "open_box"):
                variants[f"{name}_{mode}"] = law.solve(src, mode)
            polys = {
                name: (obj, src),
                f"{name}_full": (law.complete(obj), variants[f"{name}_full"]),
            }
            if name == "field":
                polys["field_flat"] = (law.complete(obj, constant=True), variants[PRIMARY])
            for meth, (poly, target) in polys.items():
                scores = grade_curve(poly, d, law, target)
                if (
                    meth != name
                    and max(scores[k] for k in ("price_max", "opening_max", "cap_max")) > TOL
                ):
                    raise ArithmeticError("Polynomial constraints failed")
                curves.append(dict(task=task, panel=panel, method=meth, n=len(p), **scores))
        for meth, v in variants.items():
            scores = metric(v, y, src, law)
            if scores["worse_rows"] or scores["variational_max"] > 1e-12:
                raise ArithmeticError("Orthogonal projection violation")
            if meth.endswith(("_full", "_sum_box", "_offset")) and scores["eff_max"] > TOL:
                raise ArithmeticError("Total constraint failed")
            detail.append(dict(task=task, panel=panel, method=meth, n=len(p), **scores))
            values[meth] = v
    return detail, curves, values


def rank(task, p, values, agent):
    net, roles = agent
    policy = roles["gradient"]
    x = Input.read(task)
    g = Grade.read(x, release_test=True)
    stage = net.stage(x.ids, x.positions, x.bcost)
    np.testing.assert_allclose(stage.p, p, rtol=0, atol=1e-13)
    if policy.waves != 1 or policy.law != "pooled":
        raise ValueError("Check prior and purchase policy")
    expected = values["exact"]
    buy = {k: purchase(stage, x, policy, v) for k, v in values.items()}
    chosen, order = buy["exact"]
    raw, unmodified = buy["field"]
    out = []
    for k, (paid, ranked) in buy.items():
        scores = g.evaluate(ranked[:, None, :])[:, 0]
        out.append(
            dict(
                task=task,
                method=k,
                n=len(p),
                calls=paid.sum(1).mean(),
                tokens=(paid * stage.fee).sum(1).mean(),
                changes=(paid != chosen).any(1).sum(),
                different=(paid != chosen).sum(),
                winners=(ranked[:, 0] != order[:, 0]).sum(),
                orders=(ranked != order).any(1).sum(),
                changes_raw=(paid != raw).any(1).sum(),
                winners_raw=(ranked[:, 0] != unmodified[:, 0]).sum(),
                weighted_gain=(paid * expected).sum(1).mean(),
                **dict(zip(NAMES, scores.mean(0), strict=True)),
            )
        )
    return out


SUM = {
    "worse_rows",
    "better_rows",
    "worse_coordinates",
    "worse_sup",
    "outside",
    "top_tiebroken",
    "top_losses",
    "changes",
    "different",
    "orders",
    "winners",
    "changes_raw",
    "winners_raw",
}


def summarize(data, group):
    rows = []
    for key, v in pd.DataFrame(data).groupby(group, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        z = dict(zip(group, key, strict=True))
        z["n"] = v.n.sum()
        for col in v.columns:
            if col in z or col == "task":
                continue
            x = np.asarray(v[col])
            if col in SUM:
                z[col] = x.sum()
            elif col.startswith("max_") or col.endswith("_max"):
                z[col] = x.max()
            elif col.endswith("rmse"):
                z[col] = np.sqrt(np.average(x**2, weights=v.n))
            elif col in NAMES:
                z[col] = x.mean()
            else:
                z[col] = np.average(x, weights=v.n)
        rows.append(z)
    return rows


def interval(estimate, resamples):
    low, high = np.quantile(resamples, [0.025, 0.975])
    return dict(estimate=estimate, low=low, high=high)


def resampling(tasks, ranks):
    keys = list(TEST)
    idx = np.random.default_rng(88213).integers(len(keys), size=(5000, len(keys)))
    all_items = []
    for data, cols in (
        (tasks, ("rmse", "mae", "eff_mae")),
        (ranks, ("changes", "winners", "ndcg10", "mrr10", "r10", "tokens")),
    ):
        f = pd.DataFrame(data).query("task in @keys")
        n = f.pivot(index="task", columns="method", values="n").loc[keys, PRIMARY].to_numpy()
        for c in cols:
            z = f.pivot(index="task", columns="method", values=c).loc[keys]
            for alt in OTHERS:
                x, y = z[PRIMARY].to_numpy(), z[alt].to_numpy()

                def diff(i, x=x, y=y, c=c, n=n):
                    w = n[i]
                    if c.endswith("rmse"):
                        return np.sqrt(np.average(x[i] ** 2, weights=w, axis=-1)) - np.sqrt(
                            np.average(y[i] ** 2, weights=w, axis=-1)
                        )
                    if c in NAMES:
                        return (x[i] - y[i]).mean(axis=-1)
                    if c in SUM:
                        return (x[i] - y[i]).sum(axis=-1) / w.sum(axis=-1)
                    return np.average(x[i] - y[i], weights=w, axis=-1)

                ci = interval(diff(np.arange(len(n))), diff(idx))
                all_items.append(dict(primary=PRIMARY, other=alt, metric=c, **ci))
    return all_items


def run(pilot):
    models = readers()
    a, b = load()
    tasks, curves, ranks = [], [], []
    if not pilot:
        agent = access()
    for task in ("android",) if pilot else (*TEST, *NEW):
        data = truth(read(task, 16)["p"], a, b) if pilot else read(task)
        rows, fields, values = audit(task, data, models, a, b)
        tasks.extend(rows)
        curves.extend(fields)
        if task in TEST:
            ranks.extend(rank(task, data["p"], values, agent))
        print(
            task,
            len(data["y"]),
            next(r["rmse"] for r in rows if r["method"] == PRIMARY),
            flush=True,
        )
    sums = summarize(tasks, ["panel", "method"])
    points = summarize(curves, ["panel", "method"])
    if pilot:
        print(sums[1], points[1])
        return
    write("conserve_tasks", tasks)
    write("conserve_curves", curves)
    write("conserve_ranks", ranks)
    write("conserve_integral", sums)
    write("conserve_probes", points)
    write("conserve_ranking", summarize(ranks, ["method"]))
    write("conserve_effects", resampling(tasks, ranks))


if __name__ == "__main__":
    run({"test": False, "pilot": True}[sys.argv[1]])

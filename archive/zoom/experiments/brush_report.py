"""Grade numerical fields, approximate integrals and isolated purchasing decisions."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.brush import MODELS, PROBE, Artist, gauss, teachings
from src.nano_order import NAMES
from src.review_gradient import diagonal, opening

from .access_eval import load
from .brush_labels import CACHE, DEST
from .common import write
from .forum_cases import Grade, Input
from .forum_index import TEST
from .gradient_mesh import purchase


def error(u, v):
    delta = np.abs(u - v)
    return dict(
        mae=delta.mean(),
        max_abs=delta.max(),
        rmse=np.sqrt(np.mean(delta**2)),
        q95=np.quantile(delta, 0.95),
        top_changes=np.sum(v.argmax(-1) != u.argmax(-1)),
    )


def compare_field(name, k, pred, d):
    t, w = teachings()
    items = []
    for group, x, a, b in [
        ("fit_times", t, d["g"], d["v"]),
        ("new_times", PROBE, d["probe"], d["other"]),
    ]:
        t0 = clock()
        u = pred.gradient(x)
        t1 = clock()
        total = pred.trajectory(x).sum(-1)
        t2 = clock()
        if u.min() < 0 or np.max(u - d["p"][:, None, :-1]) > 1e-10:
            raise ValueError("Gradient outside analytic bounds")
        drift = total - (b - d["v"][:, [0]])
        items.append(
            dict(
                task=name,
                model=k,
                n=len(u),
                times=group,
                points=len(x),
                values=a.size,
                gradient_s=t1 - t0,
                trajectory_s=t2 - t1,
                path_mean=np.mean(abs(drift)),
                path_max=np.max(abs(drift)),
                **error(a, u),
            )
        )
    return items


def benchmark(name, p, models, a, b):
    # Every method sees the same first 50 equations. Reverse the order on repetition.
    cap = p[:50]
    jobs = {
        "gauss16": lambda: diagonal(cap, a, b),
        "gauss2": lambda: diagonal(cap, a, b, 2),
        "opening": lambda: opening(cap, a, b),
        **{k: (lambda v=v: v.draw(cap).integral()) for k, v in models.items()},
    }
    out = []
    for rep in range(3):
        names = list(jobs)
        if rep == 1:
            names = names[::-1]
        for k in names:
            start = clock()
            v = jobs[k]()
            dt = clock() - start
            out.append(dict(task=name, n=len(cap), method=k, rep=rep, seconds=dt, checksum=v.sum()))
    return out


def applications(d, models, rate, a, b):
    p = d["p"]
    fields = {}
    times = {}
    values = {}
    for k, obj in models.items():
        t = clock()
        fields[k] = obj.draw(p)
        part = clock()
        values[k] = fields[k].integral()
        end = clock()
        times[k] = (part - t, end - part)
    for k in ("gauss16", "gauss2", "opening", "mean"):
        t = clock()
        if k == "mean":
            v = p[:, :-1] * rate
        elif k == "opening":
            v = opening(p, a, b)
        else:
            v = diagonal(p, a, b, 16 if k == "gauss16" else 2)
        times[k] = (clock() - t, 0.0)
        values[k] = v
    if np.max(abs(values["gauss16"] - d["y"])) > 1e-11:
        raise ArithmeticError("Recomputation mismatch")
    for rule in ("left", "quad"):
        for n in (1, 2, 4, 8, 16, 32, 64) if rule == "left" else (1, 2, 4, 8, 16):
            t = clock()
            if rule == "left":
                x = np.arange(n) / n
                w = np.ones(n) / n
            else:
                x, w = gauss(n)
            k = f"{rule}_{n}"
            v = fields["field"].gradient(x)
            values[k] = np.einsum("ntm,t->nm", v, w)
            times[k] = (times["field"][0], clock() - t)
    return values, fields, times


def summarize(rows, field, prices):
    # Cost and error over every equation. Ranking quality is the macro community mean.
    df = pd.DataFrame(rows)
    out = []
    for (real, mode), v in df.groupby(["panel", "method"]):
        z = dict(panel=real, method=mode, tasks=len(v))
        for k in [
            "n",
            "draw_s",
            "integrate_s",
            "predict_s",
            "rank_s",
            "top_changes",
            "changes",
            "different",
            "decisions",
            "winners",
        ]:
            z[k] = v[k].sum(min_count=1)
        for k in ["max_abs", "eff_max", "quadrature_max"]:
            z[k] = v[k].max()
        for k in ["mae", "eff_mae", "quadrature_mae"]:
            z[k] = np.average(v[k], weights=v.n)
        z["rmse"] = np.sqrt(np.average(v.rmse**2, weights=v.n))
        for k in [*NAMES, "calls", "tokens"]:
            z[k] = v[k].mean()
        out.append(z)
    write("brush", out)
    panels = []
    for (real, kind, values), v in pd.DataFrame(field).groupby(["panel", "model", "times"]):
        panels.append(
            dict(
                panel=real,
                model=kind,
                points=values,
                n=v.n.sum(),
                values=v["values"].sum(),
                draw_s=v.gradient_s.sum(),
                path_s=v.trajectory_s.sum(),
                mae=np.average(v.mae, weights=v.n),
                rmse=np.sqrt(np.average(v.rmse**2, weights=v.n)),
                max_abs=v.max_abs.max(),
                top_changes=v.top_changes.sum(),
                path_mean=np.average(v.path_mean, weights=v.n),
                path_max=v.path_max.max(),
            )
        )
    write("brush_field", panels)
    real = df[df.panel == "forums"]
    q = real.pivot(index="task", columns="method", values="ndcg10")
    times = real.pivot(index="task", columns="method", values="predict_s")
    median = pd.DataFrame(prices).groupby(["task", "method"]).seconds.median().unstack()
    assert len(q) == len(TEST)
    counts = np.random.default_rng(9987).multinomial(len(q), np.full(len(q), 1 / len(q)), size=5000)
    diffs = []
    for main in MODELS:
        for alt in ["gauss16", "gauss2", "integral", "opening", "mean", "isolated", "short"]:
            if main == alt:
                continue
            delta = (q[main] - q[alt]).to_numpy()
            draws = counts @ delta / len(q)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            lower, upper = np.quantile(
                (counts @ times[alt]) / (counts @ times[main]), [0.025, 0.975]
            )
            changes = dict(
                method=main,
                base=alt,
                score=q[main].mean(),
                control=q[alt].mean(),
                delta=delta.mean(),
                lo=lo,
                hi=hi,
                speed=times[alt].sum() / times[main].sum(),
                speed_lo=lower,
                speed_hi=upper,
                subset_speed=median[alt].sum() / median[main].sum() if alt in median else np.nan,
                min_drop=(delta.sum() - delta.max()) / (len(q) - 1),
                max_drop=(delta.sum() - delta.min()) / (len(q) - 1),
            )
            diffs.append(changes)
            if main == "field":
                print(
                    main,
                    alt,
                    *[round(changes[k], 6) for k in ("delta", "lo", "hi", "speed")],
                    flush=True,
                )
    write("brush_diff", diffs)


def run():
    specs = json.loads((DEST / "methods.json").read_text())
    models = {k: Artist.load(k, DEST / f"{k}.npz") for k in MODELS}
    net, roles = load()
    policy = roles["gradient"]
    a, b = net.off[0], net.on[0]
    records = []
    field = []
    prices = []
    for name in (*TEST, "ordinary", "adverse"):
        t = clock()
        with np.load(CACHE / f"{name}.npz") as f:
            d = dict(f)
        panel = "forums" if name in TEST else name
        p = d["p"]
        values, fields, times = applications(d, models, specs["mean_rate"], a, b)
        for k in ("field", "short"):
            field.extend(dict(panel=panel, **item) for item in compare_field(name, k, fields[k], d))
        if name in TEST:
            prices.extend(benchmark(name, p, models, a, b))
            x = Input.read(name)
            g = Grade.read(x, release_test=True)
            stage = net.stage(x.ids, x.positions, x.bcost)
            np.testing.assert_allclose(stage.p, p, rtol=0.0, atol=1e-13)
            chosen, order = purchase(stage, x, policy, d["y"])
        for k, v in values.items():
            z = error(v, d["y"])
            z.update(task=name, panel=panel, n=len(p), method=k)
            z["draw_s"], z["integrate_s"] = times[k]
            z["predict_s"] = sum(times[k])
            efficiency = np.abs(v.sum(-1) - d["y"].sum(-1))
            z.update(eff_max=efficiency.max(), eff_mae=efficiency.mean())
            residual = (
                abs(v - values["field"]) if k.startswith(("left_", "quad_")) else np.zeros_like(v)
            )
            z.update(quadrature_max=residual.max(), quadrature_mae=residual.mean())
            if name in TEST:
                now = clock()
                paid, o = purchase(stage, x, policy, v)
                price = clock() - now
                rank = g.evaluate(o[:, None, :])[:, 0]
                z.update(
                    rank_s=price,
                    calls=paid.sum(1).mean(),
                    tokens=(paid * stage.fee).sum(1).mean(),
                    changes=(paid != chosen).any(1).sum(),
                    different=(paid != chosen).sum(),
                    decisions=(o != order).any(1).sum(),
                    winners=(o[:, 0] != order[:, 0]).sum(),
                    **dict(zip(NAMES, rank.mean(0), strict=True)),
                )
            else:
                z.update(
                    dict.fromkeys(
                        [
                            "rank_s",
                            "calls",
                            "tokens",
                            "changes",
                            "different",
                            "decisions",
                            "winners",
                            *NAMES,
                        ],
                        np.nan,
                    )
                )
            records.append(z)
        print(name, len(p), round(clock() - t, 3), flush=True)
    write("brush_tasks", records)
    write("brush_timings", prices)
    write("brush_field_tasks", field)
    summarize(records, field, prices)


if __name__ == "__main__":
    run()

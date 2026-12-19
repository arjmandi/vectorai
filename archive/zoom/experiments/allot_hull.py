"""Choose every static policy in hindsight and again inside each resample."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import fixed, upper
from src.reading_budget import log_wait

from .allot_select import CAPS
from .common import write
from .fragment_fit import prediction
from .hop_data import titles
from .race_calibrate import pred
from .race_panel import Panel
from .race_select import CHOICE

STEPS = np.arange(32, 4097, 32)
PRICES = (0.0, 0.5, 1.0, 1.5, 2.0)
BASE = ("selected", "mandatory", "limited", "direct")
BOTH = ("both_selected", "both_mandatory", "both_direct")
SCORES = ("complete", "fraction", "reward")


def group(j):
    return 35 if j == 37 else j


def inputs(d, cfg):
    prior = d.prior.astype("d")
    change = np.load(pred(cfg["arm"], cfg["epoch"], d.j)).astype("d")
    yield "prior", prior
    yield "integral", prior + cfg["blend"] * change
    yield "large", np.load(prediction("full_large", d.j)).astype("d")
    yield "both", np.load(prediction("full_both", d.j)).astype("d")


def cases(part):
    config = json.loads(CHOICE.read_text())["nested"]["survival"]
    rows = []
    for j in titles(part):
        d = Panel(j)
        m = d.subsets.get("primary", np.zeros(d.n, bool))
        for name, x in inputs(d, config):
            for price in PRICES:
                pr = x - price * log_wait(d.cost, 1024.0)
                costs, bits = fixed(pr, d.cost, d.hit, STEPS)
                found = np.bitwise_count(bits)
                w = costs.sum(0)
                c = (found == d.required)[m].sum(0) / max(1, m.sum())
                f = (found / d.required)[m].sum(0) / max(1, m.sum())
                grid = [("depth", k) for k in range(1, 65)] + [
                    (r, int(k)) for r in ("prefix", "fill") for k in STEPS
                ]
                assert len(grid) == len(c)
                for k, (style, budget) in enumerate(grid):
                    rows.append(
                        dict(
                            book=j,
                            n=d.n,
                            labels=int(m.sum()),
                            source=name,
                            price=price,
                            style=style,
                            cap=budget,
                            words=w[k],
                            complete=c[k],
                            fraction=f[k],
                        )
                    )
        print(j, len(rows), flush=True)
    tag = "allot_hull_" + part
    df = pd.DataFrame(rows)
    df.to_csv(
        RESULTS / (tag + "_points.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0}
    )


def joined(part):
    samples = titles(part)
    names = [j for j in samples if group(j) == j]
    g = len(names)
    weights = (np.array(names)[:, None] == np.array(list(map(group, samples)))[None, :]).astype("d")
    stat = pd.read_csv(RESULTS / f"allot_hull_{part}_points.csv.gz")
    n = stat.groupby("book").n.first().reindex(samples).to_numpy()
    stat["setting"] = (
        stat.source
        + "-"
        + stat.price.astype(str)
        + "-"
        + stat["style"]
        + "-"
        + stat.cap.astype(str)
    )
    vals = {}
    for col in ("words", "complete", "fraction"):
        sel = stat.pivot(index="book", columns="setting", values=col).loc[samples]
        keys = np.r_[np.array(["empty"]), sel.columns.to_numpy()]
        if col != "words" and 37 in samples:
            assert (sel.loc[37] == 0.0).all()
        vals[col] = np.column_stack([np.zeros(g), weights @ sel.to_numpy()])
    vals["reward"] = vals["complete"] + 0.5 * vals["fraction"]
    blocks = []
    calls = []
    for label in ["allot", "allot_repair", "allot_both"]:
        frame = pd.read_csv(RESULTS / f"{label}_{part}_books.csv")
        blocks.append(frame[(frame.subset == "primary") & (frame.cap > 0)])
        calls.append(pd.read_csv(RESULTS / f"{label}_{part}_work.csv"))
    d = pd.concat(blocks)
    work = pd.concat(calls)
    paid = work.groupby(["book", "cap", "method"]).agg({"words": "sum", "n": "sum"}).reset_index()

    def series(v, c, rows):
        table = v.pivot(index="book", columns=["method", "cap"], values=c)
        return (
            table.loc[rows, [(m, k) for m in BASE + BOTH for k in CAPS]]
            .to_numpy()
            .reshape(len(rows), -1, len(CAPS))
        )

    if not (series(paid, "n", samples) == n[:, None, None]).all():
        raise ValueError("Billing counts")
    amount = np.einsum("ab,bcd->acd", weights, series(paid, "words", samples))
    data = {"words": amount}
    data.update({metric: series(d, metric, names) for metric in SCORES})
    assert np.isfinite(np.stack(list(data.values()))).all()
    return vals, keys, weights @ n, data


def count(g, reps):
    rng = np.random.default_rng(572149)
    return np.vstack(
        [np.ones(g), np.ones((g, g)) - np.eye(g), rng.multinomial(g, np.full(g, 1 / g), size=reps)]
    )


def compare(part, reps):
    static, names, counted, actual = joined(part)
    n = len(counted)
    w = count(n, reps)
    output = []
    key = BASE + BOTH
    for buy in [False, True]:
        eligible = np.array([buy or x.split("-")[0] not in ("large", "both") for x in names])
        keys = names[eligible]
        print("reviewed", buy, len(keys), flush=True)
        for metric in SCORES:
            solved = []
            for start in range(0, len(w), 96):
                a = w[start : start + 96]
                trials = a @ counted
                mass = a.sum(1)
                budget = (a @ actual["words"].reshape(n, -1)).reshape(
                    len(a), len(key), len(CAPS)
                ) / trials[:, None, None]
                target = np.concatenate([budget, budget.mean(2, keepdims=True)], 2).reshape(
                    len(a), -1
                )
                cost = a @ static["words"][:, eligible] / trials[:, None]
                outcome = a @ static[metric][:, eligible] / mass[:, None]
                v, lft, rgt, p = upper(cost, outcome, target)
                if start == 0:
                    proposal = np.stack(
                        [target[0], lft[0], rgt[0], p[0], cost[0, lft[0]], cost[0, rgt[0]]], 1
                    ).reshape(len(key), 5, -1)
                solved.append(v.reshape(len(a), len(key), 5))
            optimum = np.concatenate(solved)
            measured = (w @ actual[metric].reshape(n, -1)).reshape(
                len(w), len(key), len(CAPS)
            ) / w.sum(1)[:, None, None]
            for i, method in enumerate(key):
                if not buy and method in BOTH:
                    continue
                for index, tag in enumerate([*CAPS, "pooled", "by_stage"]):
                    if tag == "by_stage":
                        b = optimum[:, i, :4].mean(1)
                        price = proposal[i, :4, 0].mean()
                        left = right = "by_stage"
                        beta = 0.0
                        spent = (
                            (1 - proposal[i, :4, 3]) * proposal[i, :4, 4]
                            + proposal[i, :4, 3] * proposal[i, :4, 5]
                        ).mean()
                    else:
                        b = optimum[:, i, index]
                        price, x, y, beta, cheap, dear = proposal[i, index]
                        left, right = keys[int(x)], keys[int(y)]
                        spent = cheap + beta * (dear - cheap)
                    if spent > price + 1.0e-9:
                        raise ValueError("Over budget")
                    score = measured[:, i, index] if index < 4 else measured[:, i].mean(1)
                    delta = score - b
                    low, high = np.quantile(delta[n + 1 :], [0.025, 0.975])
                    leave = delta[1 : n + 1]
                    output.append(
                        dict(
                            review=buy,
                            method=method,
                            metric=metric,
                            level=tag,
                            alternatives=len(keys),
                            groups=n,
                            bootstrap=reps,
                            mean_words=price,
                            mix_words=spent,
                            achieved=score[0],
                            static=b[0],
                            difference=delta[0],
                            low=low,
                            high=high,
                            deletion_min=leave.min(),
                            deletion_max=leave.max(),
                            left=left,
                            right=right,
                            weight=beta,
                        )
                    )
            print(metric, output[-1]["difference"], flush=True)
    write("allot_hull_" + part, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    p.add_argument("--reps", type=int, default=5000)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if not args.reuse:
        cases(args.part)
    compare(args.part, args.reps)

"""Grade choices made before the replies. Recompute the empirical fixed-cost frontier."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from src.allowance import SCALE, gains
from src.data import RESULTS
from src.frontier import upper
from src.opportunity_net import distribution

from .common import write
from .hard_batch import CHOICE, facts, forecasts, groups, read, route
from .value_data import ROOT
from .value_read import BUDGETS, PICK, Calls, calibration, crop, menu, models
from .value_select import DECISION, aggregate, campaigns, describe

SCORES = ("em", "f1", "hit", "joint")


def tag(t):
    return str(t["k"]) + "_" + t["method"]


def prior(c, blocks):
    table = read(c.split)
    archive = pd.read_csv(RESULTS / f"hard_batch_{c.split}.csv")
    np.testing.assert_array_equal(table["rows"], c.a["rows"])
    np.testing.assert_array_equal(table["late"], c.late)
    y, cost, _ = facts(table)
    prices = forecasts(table)
    plan = json.loads(CHOICE.read_bytes())
    controls = {}
    for cap in BUDGETS:
        settings = plan[str(cap)]
        for head in ("single", "double"):
            v = gains(prices[head], settings[head])
            which, _ = route(blocks, cost, v, cap)
            result = y[c.index, which]
            cols = [*SCORES[:3], "grounded", "reads", "tokens"]
            expected = archive[(archive.cap == cap) & (archive.method == head)]
            np.testing.assert_allclose(result[:, :6].mean(0), expected[cols].iloc[0], rtol=1.0e-6)
            controls[head, cap] = result[:, :4]
    baseline = table["values"][:, -1, :4]
    np.testing.assert_allclose(c.baseline(), baseline, atol=1.0e-6)
    return dict(
        **{f"previous_{i}": np.column_stack([y[:, i, :4], cost[:, i]]) for i in range(y.shape[1])},
        original8=table["values"][:, -1, [0, 1, 2, 3, 5]],
    ), controls


def validation(c, k, d):
    stats = calibration(d, c)
    acc = []
    for i in range(4):
        success = c.gold[:, :k]
        original = c.a["head"][:, :k, 2]
        order = np.argsort(-(c.a["prior"][:, :k] + 2 * original), axis=1, kind="stable")
        r = d.positive[:, :, i]
        bg = d.null[:, :, i]
        good = success[:, :, None] * r + (1 - success[:, :, None]) * bg
        observation = c.x[:, :k, i]
        for outcome in ("strong", "same", "strong_same"):
            possible = np.arange(good.shape[2])
            mask = {
                "strong": possible >= 9,
                "same": possible % 3 == 2,
                "strong_same": (possible >= 9) & (possible % 3 == 2),
            }[outcome]
            expected = good[:, :, mask].sum(2)
            observed = mask[observation]
            residual = np.take_along_axis(observed - expected, order, axis=1)
            for a, b in [(0, 1), (1, 2), (2, 3)]:
                if b >= k:
                    continue
                u, v = residual[:, a], residual[:, b]
                both = success[c.index, order[:, a]] + success[c.index, order[:, b]] == 0
                for cond, idx in (("all", np.ones(c.n, bool)), ("negative", both)):
                    if idx.sum() < 2:
                        continue
                    acc.append(
                        dict(
                            k=k,
                            mode=outcome,
                            w=i,
                            first=a,
                            second=b,
                            group=cond,
                            n=int(idx.sum()),
                            residual_a=u[idx].mean(),
                            residual_b=v[idx].mean(),
                            cross=(u[idx] * v[idx]).mean(),
                            corr=np.corrcoef(u[idx], v[idx])[0, 1],
                        )
                    )
    return dict(k=k, **stats), acc


def evaluate(split):
    c = Calls(split)
    plan = json.loads(DECISION.read_bytes())
    blocks = groups(c.a, c.split)
    fixed, original = prior(c, blocks)
    net = models(json.loads(PICK.read_bytes())["chosen"])
    details = []
    charges = []
    metrics = []
    residual = []
    chosen = {}
    outcomes = dict(original)
    effort = {}
    beta = {}
    for k in (2, 4, 8):
        configs = [op for op in plan["all"] if op["k"] == k]
        model = distribution(net, crop(c.a, k), k)
        m = menu(crop(c.a, k))
        item, r = validation(c, k, model)
        metrics.append(item)
        residual.extend(r)
        # Constant menu entries applied uniformly across all questions.
        values = c.payoffs(m, model, 0.25)
        for i, name in enumerate(m.labels):
            fixed[f"k{k}_{name}"] = np.column_stack([values[:, i], m.cost[:, i]])
        bound = values[:, :, 1] + 0.25 * values[:, :, 2]
        oracle = np.rint((bound - bound[:, :1]) * SCALE).astype("i")
        for cap in BUDGETS:
            choice, _ = route(blocks, m.cost, oracle, cap)
            outcomes[f"{k}_oracle", cap] = values[c.index, choice]
        for op, m, law, value in campaigns(c, k, configs, net):
            name = tag(op)
            beta[name] = op
            print(k, name, flush=True)
            if op["method"] == "law":
                z = law.prices(op["weight"])[0].max(axis=1)
            else:
                z = None
            for cap in BUDGETS:
                choice, timing = route(blocks, m.cost, value, cap, collect=True)
                y, j, s = c.trial(m, law, choice, op["judge"], op["force"])
                record = describe(c, blocks, m, choice, y, j, s, value, cap)
                observed = (y[:, 3] + op["weight"] * y[:, 2]).mean()
                projected = np.nan if z is None else z.mean() + record["input_value"]
                details.append(
                    dict(name=name, **op, **record, projected=projected, actual=observed)
                )
                for w in timing:
                    charges.append(dict(name=name, **w))
                chosen[name, cap] = np.column_stack((choice, j, s))
                outcomes[name, cap] = y
                effort[name, cap] = m.cost[c.index, choice]
    stem = "value_" + split
    write(stem + "_grades", details)
    write(stem + "_blocks", charges)
    write(stem + "_models", metrics)
    write(stem + "_residual", residual)
    report = []
    for (name, cap), y in outcomes.items():
        report.append(dict(name=name, cap=cap, **aggregate(c, y)))
    write(stem + "_scores", report)
    write(
        stem + "_fixed",
        [
            dict(name=label, tokens=t[:, -1].mean(), **aggregate(c, t[:, :4]))
            for label, t in fixed.items()
        ],
    )
    labels = list(fixed)
    table = np.stack(list(fixed.values()), axis=1)
    ids = [f"{label}|{z}" for label, z in outcomes]
    keys = [f"{label}|{z}" for label, z in chosen]
    np.savez_compressed(
        ROOT / (stem + ".npz"),
        labels=labels,
        table=table,
        ids=ids,
        answers=np.stack(list(outcomes.values())),
        keys=keys,
        choice=np.stack(list(chosen.values())),
        effort=np.stack(list(effort.values())),
    )
    a = pd.DataFrame(report)
    print(
        a[a.cap == 96][["name", "f1", "hit", "late_f1", "late_hit", "hard_f1"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def resampling(cluster):
    ids, inv = np.unique(cluster, return_inverse=True)
    total = np.bincount(inv)
    gen = np.random.default_rng(59104)
    freq = gen.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), 5000)
    weights = np.vstack([np.ones(len(ids)), freq])

    def projection(data):
        z = data.reshape(len(inv), -1)
        acc = np.zeros((len(ids), z.shape[1]))
        np.add.at(acc, inv, z)
        return weights @ acc / (weights @ total)[:, None]

    return projection


def ci(z):
    lo, hi = np.quantile(z[1:], [0.025, 0.975])
    return dict(value=z[0], low=lo, high=hi)


def audit(split):
    c = Calls(split)
    plan = json.loads(DECISION.read_bytes())
    wanted = list(
        dict.fromkeys(
            [
                tag(plan[z])
                for z in ("primary", "model", "direct", "leading", "fast")
                if plan[z] is not None
            ]
            + ["2_law", "4_law", "8_law"]
        )
    )
    stem = "value_" + split
    with np.load(ROOT / (stem + ".npz")) as f:
        labels = f["labels"].tolist()
        table = f["table"]
        main = {k: y for k, y in zip(f["ids"].tolist(), f["answers"], strict=True)}
        spend = {k: y for k, y in zip(f["keys"].tolist(), f["effort"], strict=True)}
    outcomes = main | {"fixed8": table[:, labels.index("original8"), :4]}
    diff = []
    for desc, take in [("all", np.ones(c.n, bool)), ("late", c.late), ("hard", c.hard)]:
        proj = resampling(c.cluster[take])
        keys = list(outcomes)
        score = proj(np.stack([v[take] for v in outcomes.values()], axis=1)).reshape(
            5001, len(keys), 4
        )
        for name, cap in product(wanted, BUDGETS):
            k = name.split("_")[0]
            key = f"{name}|{cap}"
            if desc != "all" and cap != 96 and not (plan["fast"] and cap == plan["fast"]["cap"]):
                continue
            position = keys.index(key)
            for other in (
                "fixed8",
                "single",
                "double",
                *(
                    k + "_" + z
                    for z in (
                        "prefix",
                        "independent",
                        "forced",
                        "raw",
                        "half",
                        "ridge",
                        "tree",
                        "oracle",
                    )
                ),
                tag(plan["primary"]),
                tag(plan["direct"]),
            ):
                address = other if other == "fixed8" else f"{other}|{cap}"
                if address == key:
                    continue
                loc = keys.index(address)
                for i, metric in enumerate(SCORES):
                    d = score[:, position, i] - score[:, loc, i]
                    diff.append(
                        dict(
                            group=desc,
                            n=take.sum(),
                            name=name,
                            cap=cap,
                            ref=other,
                            metric=metric,
                            first=score[0, position, i],
                            second=score[0, loc, i],
                            **ci(d),
                        )
                    )
    write(stem + "_diff", pd.DataFrame(diff).drop_duplicates().to_dict("records"))
    frontier = []
    proj = resampling(c.cluster)
    cost = proj(table[:, :, -1])
    keys = [f"{n}|{cap}" for n, cap in product(wanted, BUDGETS)]
    target = proj(np.column_stack([spend[o] for o in keys]))
    for j in (1, 2, 3):
        value = proj(table[:, :, j])
        live = proj(np.column_stack([main[k][:, j] for k in keys]))
        mix = upper(cost, value, target)
        for q, key in enumerate(keys):
            name, cap = key.split("|")
            first = labels[mix.left[0, q]]
            second = labels[mix.right[0, q]]
            frontier.append(
                dict(
                    name=name,
                    cap=int(cap),
                    metric=SCORES[j],
                    n=len(labels),
                    budget=target[0, q],
                    score=live[0, q],
                    fixed=mix.value[0, q],
                    left=first,
                    right=second,
                    right_weight=mix.weight[0, q],
                    **ci(live[:, q] - mix.value[:, q]),
                )
            )
    write(stem + "_frontier", frontier)
    print(
        pd.DataFrame(frontier).query("cap==96 and metric=='f1'").round(5).to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["score", "audit"])
    p.add_argument("part", choices=["check", "test", "adv"])
    x = p.parse_args()
    (audit if x.task == "audit" else evaluate)(x.part)

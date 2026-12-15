"""Follow-up on response cost. Validation choices stay fixed under shift."""

import json
import sys

import numpy as np
import pandas as pd

from src.allowance import SCALE, gains
from src.frontier import upper
from src.offer_groups import pricing
from src.opportunity_net import distribution

from .common import write
from .hard_batch import CHOICE, facts, forecasts, groups, read, route
from .value_data import ROOT
from .value_eval import ci, resampling
from .value_group import CAPS, COLS, DECISION, balanced, grades
from .value_read import PICK, Calls, menu, models
from .value_select import aggregate


def key(op):
    return f"{op['method']}_{int(op['eta'])}_{float(op['weight']):g}"


def identifier(op):
    return f"{key(op)}|{op['cap']}"


def controls(c, blocks, m, law):
    table = read(c.split)
    np.testing.assert_array_equal(table["rows"], c.a["rows"])
    y, cost, _ = facts(table)
    prices = forecasts(table)
    settings = json.loads(CHOICE.read_bytes())
    all_values = c.payoffs(m, law, 0.25)
    benefit = all_values[:, :, 1] + 0.25 * all_values[:, :, 2]
    oracle = np.rint((benefit - benefit[:, :1]) * SCALE).astype("i")
    out = {}
    for cap in CAPS:
        for head in ("single", "double"):
            v = gains(prices[head], settings[str(cap)][head])
            which, _ = route(blocks, cost, v, cap)
            out[f"{head}|{cap}"] = y[c.index, which, :4]
        idx, _ = route(blocks, m.cost, oracle, cap)
        out[f"8_oracle|{cap}"] = all_values[c.index, idx]
    with np.load(ROOT / f"value_{c.split}.npz") as f:
        for k, r in zip(f["ids"].tolist(), f["answers"], strict=True):
            if k in out:
                np.testing.assert_allclose(out[k], r, rtol=0.0, atol=2e-7)
            elif k.split("|")[0] in ("8_tree", "8_law", "8_forced", "8_independent"):
                out[k] = r
    out["fixed8"] = c.baseline()
    return out


def statistics(c, project, y):
    # Reweight the entire set of questions by article. Use the same weights in
    # every conditional mean, every benchmark and every fitted upper frontier.
    result = {}
    for col, name in enumerate(("em", "f1", "hit", "joint")):
        result[name] = project(y[:, :, col])
    for mask, name in ((c.late, "late"), (c.hard, "hard")):
        count = project(mask[:, None])
        if count.min() <= 0:
            raise ValueError("Missing entire support in a bootstrap draw")
        for col, metric in ((1, "f1"), (2, "hit")):
            result[name + "_" + metric] = project(mask[:, None] * y[:, :, col]) / count
    result["balanced"] = balanced(result)
    return result


def compare(c, out, paid, stem):
    project = resampling(c.cluster)
    names = list(out)
    scores = statistics(c, project, np.stack(list(out.values()), axis=1))
    diff = []
    for i, op in enumerate(names):
        if op not in paid:
            continue
        label, cap = op.split("|")
        for j, other in enumerate(names):
            name = other.split("|")[0]
            if j == i or (other != "fixed8" and other.split("|")[1] != cap):
                continue
            for metric, vals in scores.items():
                diff.append(
                    dict(
                        name=label,
                        cap=int(cap),
                        ref=name,
                        metric=metric,
                        first=vals[0, i],
                        second=vals[0, j],
                        **ci(vals[:, i] - vals[:, j]),
                    )
                )
    write(stem + "_diff", diff)
    return {f: v[:, [names.index(b) for b in paid]] for f, v in scores.items()}


def fixed(c, m, law, options):
    with np.load(ROOT / f"value_{c.split}.npz") as f:
        t = f["table"]
        yield f["labels"].tolist(), t[:, :, :4], t[:, :, 4]
        del t
    # Give static policies every alternative decision rule used here, too.
    branches = [("forced", 0), ("margin", 0)]
    branches += sorted(
        {("tilt", op["eta"]) for op in options if op["method"] == "tilt" and op["eta"]}
    )
    for name, p in branches:
        reward = pricing(c.a, m, law, name, p)
        values = np.empty((c.n, len(m.labels), 4))
        for idx in range(len(m.labels)):
            j, t = reward.replay(m.plan[:, idx], c.x, c.raw)
            values[:, idx] = c.outcome(j, t)
        yield [f"{name}_{p}_{z}" for z in m.labels], values, m.cost


def frontier(c, m, law, opts, scores, paid, stem):
    project = resampling(c.cluster)
    labels = []
    fixed_values = []
    price = []
    targets = project(np.column_stack(list(paid.values())))
    for names, y, cost in fixed(c, m, law, opts):
        labels.extend(names)
        fixed_values.append(statistics(c, project, y))
        price.append(project(cost))
    quota = np.column_stack(price)
    rows = []
    for metric, observed in scores.items():
        static = np.column_stack([x[metric] for x in fixed_values])
        mix = upper(quota, static, targets)
        for i, k in enumerate(paid):
            name, cap = k.split("|")
            rows.append(
                dict(
                    name=name,
                    cap=int(cap),
                    metric=metric,
                    n=len(labels),
                    budget=targets[0, i],
                    score=observed[0, i],
                    fixed=mix.value[0, i],
                    left=labels[mix.left[0, i]],
                    right=labels[mix.right[0, i]],
                    right_weight=mix.weight[0, i],
                    **ci(observed[:, i] - mix.value[:, i]),
                )
            )
    write(stem + "_frontier", rows)


def main(split):
    c = Calls(split)
    stem = "protect_" + split
    net = models(json.loads(PICK.read_bytes())["chosen"])
    plan = json.loads(DECISION.read_bytes())
    opts = plan["all"]
    m = menu(c.a)
    blocks = groups(c.a, c.split)
    out = {}
    paid = {}
    actions = {}
    detail = []
    timing = []
    for record, y, j, spend, lines in grades(c, m, net, opts, track=True):
        k = identifier(record)
        detail.append(dict(name=key(record), **record))
        out[k] = y
        paid[k] = spend
        actions[k] = j
        timing.extend(dict(name=key(record), **row) for row in lines)
    write(stem + "_grades", detail)
    write(stem + "_blocks", timing)
    a = pd.DataFrame(detail)
    frozen = set(identifier(v) for x, v in plan.items() if x != "all" and v)
    print(
        a[[identifier(row) in frozen for row in detail]][COLS].round(5).to_string(index=False),
        flush=True,
    )
    law = distribution(net, c.a, 8).verify()
    old = controls(c, blocks, m, law)
    out.update(old)
    raw = []
    for name, y in out.items():
        stat = aggregate(c, y)
        raw.append(dict(id=name, balanced=balanced(stat), **stat))
    write(stem + "_scores", raw)
    np.savez_compressed(
        ROOT / (stem + ".npz"),
        labels=list(out),
        answers=np.stack(list(out.values())),
        keys=list(paid),
        effort=np.stack(list(paid.values())),
        choice=np.stack(list(actions.values())),
    )
    scores = compare(c, out, paid, stem)
    print("Fixed mixtures", flush=True)
    frontier(c, m, law, opts, scores, paid, stem)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        main(split)

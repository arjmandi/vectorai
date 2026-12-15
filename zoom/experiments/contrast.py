"""Compare absolute limits, relative limits and simple direct margin rules."""

import json
import sys

import numpy as np

from src.contrast import complete, solve
from src.data import CACHE, OUT, RESULTS

from .common import hull, write
from .pair_eval import compare
from .pair_net import Pairs


def panel(split, tag):
    a = Pairs(split)
    x = np.load(CACHE / f"pair-model-{split}-{tag}.npy").astype("d")
    d = json.loads((OUT / f"pair_{tag}.json").read_text())
    return a, x, d["direct"]


def result(p, x, rule):
    b = p.s
    i = np.arange(len(b))
    z = solve(b, p.n, lambda r, c: x[r, c], **rule)
    direct = complete(b, x, p.n, **rule)
    assert np.array_equal(z.winner, direct)
    return np.column_stack([z.winner, z.reads, p.labels[i, z.winner]])


def pick(tag):
    a, x, m = panel("tune", tag)
    target = int((a.labels[np.arange(len(x)), (a.s + m * x).argmax(1)] == 2).sum())
    table = []
    for shape in ["clip", "tanh", "soft"]:
        for cap in [
            0.3,
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.25,
            2.5,
            2.75,
            3.0,
            3.5,
            4.0,
            4.5,
            5.0,
            6.0,
            8.0,
            12.0,
        ]:
            for scale in [0.25, 0.5, 0.7, 1.0, 1.3, 1.75, 2.5, 4.0]:
                params = dict(shape=shape, cap=cap, scale=scale)
                z = result(a, x, params)
                table.append(
                    dict(
                        **params,
                        correct=int((z[:, 2] == 2).sum()),
                        calls=z[:, 1].mean(),
                        zero=(z[:, 1] == 0).mean(),
                    )
                )
    select = {}
    for slack in [0, 2, 4, 8, 12, 24]:
        pool = [r for r in table if r["correct"] >= target - slack]
        if pool:
            best = min(pool, key=lambda r: (r["calls"], -r["correct"]))
            select["relative-" + str(slack)] = {k: best[k] for k in ["cap", "scale", "shape"]}
    best = max(table, key=lambda r: (r["correct"], -r["calls"]))
    select["relative-best"] = {k: best[k] for k in ["cap", "scale", "shape"]}
    write("contrast_select_" + tag, table)
    (OUT / f"contrast_{tag}.json").write_text(json.dumps(select, indent=2) + "\n")
    print(select, flush=True)


def evaluate(split, tag):
    a, x, f = panel(split, tag)
    n = len(x)
    idx = np.arange(n)
    select = json.loads((OUT / f"contrast_{tag}.json").read_text())
    data = {"relative-" + k.split("-")[1]: result(a, x, v) for k, v in select.items()}
    old = np.load(RESULTS / f"pair_{split}_{tag}.npz")
    for k in old.files:
        if k not in ["top4_bound"]:
            data[k] = old[k]
    # The per-candidate margin can score a different-sized subset on every question.
    for c in [
        0.1,
        0.2,
        0.3,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        2.75,
        3.0,
        3.5,
        4.0,
        4.5,
        5.0,
        6.0,
        7.0,
        8.0,
        12.0,
    ]:
        width = np.minimum(1 + (a.s[:, 1:] + c > a.s[:, :1]).sum(1), a.n)
        w = np.where(np.arange(4)[None, :] < width[:, None], a.s + f * x, -np.inf).argmax(1)
        reads = np.where(width == 1, 0, width)
        data["within-" + str(c)] = np.column_stack([w, reads, a.labels[idx, w]])
    rows = []
    full = data["weighted4"][:, 0]
    for k, v in data.items():
        w, reads, h = v.T
        for group, g in [
            ("all", idx >= 0),
            ("late", a.labels[:, 2:].max(1) == 2),
            ("low", a.s[:, 0] - a.s[:, 1] < 2),
        ]:
            if not np.any(g):
                continue
            correct = (h[g] == 2).astype(int)
            paired = compare(correct - (data["weighted4"][g, 2] == 2).astype(int))
            rows.append(
                dict(
                    method=k,
                    group=group,
                    n=int(g.sum()),
                    pair_em=correct.mean(),
                    recall=h[g].mean() / 2,
                    calls=reads[g].mean(),
                    zero=(reads[g] == 0).mean(),
                    different=int((w[g] != full[g]).sum()),
                    **paired,
                )
            )
    name = "contrast_" + split + "_" + tag
    write(name, rows)
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        **{k: v.astype("i1") for k, v in data.items() if k.startswith(("within-", "relative-"))},
    )
    cmp = []
    for k in select:
        budget = data[k][:, 1].mean()
        print(split, k, budget, (data[k][:, 2] == 2).mean(), flush=True)
        for group, prefixes in [
            ("fixed", ("lexical", "weighted")),
            ("margin", ("lexical", "weighted", "margin")),
            ("all", ("lexical", "weighted", "margin", "within-", "economy", "best")),
        ]:
            options = [r for r in rows if r["group"] == "all" and r["method"].startswith(prefixes)]
            val, i, j, alpha = hull(
                [r["calls"] for r in options], [r["pair_em"] for r in options], budget
            )
            q, r = options[i]["method"], options[j]["method"]
            t = (
                (data[k][:, 2] == 2)
                - alpha * (data[q][:, 2] == 2)
                - (1 - alpha) * (data[r][:, 2] == 2)
            )
            v, c = np.unique(t, return_counts=True)
            z = np.random.default_rng(625).multinomial(n, c / n, size=4000) @ v / n
            lo, hi = np.quantile(z, [0.025, 0.975])
            cmp.append(
                dict(
                    method=k,
                    scope=group,
                    budget=budget,
                    left=q,
                    right=r,
                    mix=alpha,
                    other=val,
                    delta=t.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(name + "_hull", cmp)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        if job == "select":
            pick(sys.argv[1])
        else:
            evaluate(job, sys.argv[1])

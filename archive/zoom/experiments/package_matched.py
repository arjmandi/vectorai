"""Give the fixed-budget solver the same second-order proof and time both paths."""

import json
import sys
import time

import numpy as np
import pandas as pd

from .common import write
from .hop_data import chapter, titles
from .hop_eval import Evidence
from .hop_fit import gather
from .package_budget import WIDTHS, solve_policy
from .package_order import CHOICE, anchors, labels_with_ids


def policies():
    return {
        **{f"fixed_{m}": (m,) for m in WIDTHS},
        "expand": WIDTHS,
        "extend": (*WIDTHS, 20, 21),
        "skip": (8, 12, 16, 20, 21),
        "single_jump": (8, 16, 20, 21),
        "late": (10, 14, 18, 20, 21),
    }


def run(split, repeat=3):
    cfg = json.loads(CHOICE.read_bytes())["selected"]
    jobs = policies()
    logs = []
    start = time.perf_counter()
    for j in titles(split):
        idx, u, edges = anchors(j)
        pair = edges[cfg["pair"]]
        truth = Evidence(chapter(j), labels_with_ids(j))
        rng = np.random.default_rng(34910 + j)
        for rep in range(repeat):
            record = {}
            for tag in rng.permutation(list(jobs)):
                order, x, gap, reward = solve_policy(u, pair, cfg, schedule=jobs[tag])
                stats = truth.evaluate(gather(idx, order))
                record[tag] = dict(
                    method=tag,
                    book=j,
                    n=len(idx),
                    sample=rep,
                    seconds=x["seconds"],
                    solve=x["solve"],
                    states=x["states"],
                    possible=x["possible"],
                    miss=int((gap > 0.01 - 1.0e-11).sum()),
                    gap=gap.mean(),
                    worst=gap.max(),
                    reward=reward.mean(),
                    stages=x["visits"],
                    width=x["width"],
                    all8=stats[8]["complete"].mean(),
                    all3=stats[3]["complete"].mean(),
                    all5=stats[5]["complete"].mean(),
                    words=stats[8]["words"].mean(),
                    cap=reward + gap,
                    objective=reward,
                )
            best = np.stack([r["objective"] for r in record.values()]).max(0)
            for row in record.values():
                cap = row.pop("cap")
                row.pop("objective")
                assert np.all(cap >= best - 1.0e-9)
                logs.append(row)
        print(split, j, len(idx), round(time.perf_counter() - start, 1), flush=True)
    tag = f"hop_matched_{split}"
    write(tag + "_logs", logs)
    table = []
    df = pd.DataFrame(logs)
    for name, g in df.groupby("method"):
        agg = g.groupby("sample").seconds.sum()
        v = dict(
            method=name,
            n=g.n.sum() // repeat,
            seconds=agg.median(),
            fast=agg.min(),
            slow=agg.max(),
            missed=int(g.miss.sum() // repeat),
            worst=float(g.worst.max()),
        )
        for k in ("states", "possible", "gap", "reward", "stages", "width"):
            v[k] = np.average(g[k], weights=g.n)
        for k in ("all3", "all5", "all8", "words"):
            v[k] = g[k].mean()
        print(name, round(v["seconds"], 3), v["missed"], round(v["all8"], 5))
        table.append(v)
    write(tag, table)
    wide = df.groupby(["book", "method"]).seconds.median().unstack()
    group = wide.index.to_numpy()
    keys, index = np.unique(np.where(group == 37, 35, group), return_inverse=True)
    rng = np.random.default_rng(477)
    mult = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), 5000)[:, index]
    detail = []
    for main in ("expand", "extend", "skip", "late"):
        for control in jobs:
            if control == main:
                continue
            ratio = (mult @ wide[control].to_numpy()) / (mult @ wide[main].to_numpy())
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            detail.append(
                dict(
                    method=main,
                    control=control,
                    ratio=wide[control].sum() / wide[main].sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(tag + "_diff", detail)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)

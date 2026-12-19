"""Conditional cost of proving posterior decisions, given the predictions."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from src.display_set import solve
from src.reading_pack import best

from .common import write
from .completion_eval import CHOICE, Reader, rank
from .fragment_fit import prediction
from .hop_data import titles
from .volume_data import full

CLOCK = time.perf_counter
PASSES = 5


def jobs(law, cost, raw):
    def direct():
        pick = rank(law.share)[:, :8]
        return pick, {}

    tasks = dict(linear=direct)
    for name in ("ideal", "frontier", "suffix", "ideal_swap", "local"):
        mode = name if name in ("ideal", "frontier", "suffix") else "ideal"
        tasks[name] = lambda mode=mode, s=name in ("local", "ideal_swap"), a=name == "local": solve(
            law, mode=mode, swaps=s, only=a
        )
    for n in (0, 1, 8, 32, 128):
        tasks[f"fixed_{n}"] = lambda n=n: solve(law, budget=n)
    for kind, u in [("share", law.share), ("direct", expit(raw.astype("d")))]:
        for style in ["bound", "all"]:
            tasks[kind + "_" + style] = lambda u=u, skip=style == "bound": best(u, cost, 1024, skip)
    return tasks


def evaluate(j, name, reps):
    r = Reader(name)
    data = r.inputs(j)
    law = r.forecast(data, r.counts(data[1]))
    cost = np.asarray([len(x.split()) for x in full(j)["docs"]], "i")[data[0]]
    raw = prediction(name, j)
    actions = jobs(law, cost, np.load(raw))
    log = []
    ref = {}
    for k, fn in actions.items():
        ref[k] = fn()
    rng = np.random.default_rng(3745 + j)
    for b in range(reps):
        for k in rng.permutation(list(actions)):
            t = CLOCK()
            a, q = actions[k]()
            dt = CLOCK() - t
            np.testing.assert_array_equal(a, ref[k][0])
            log.append(dict(book=j, n=len(cost), method=k, repeat=b, seconds=dt))
    rows = []
    for k, (a, q) in ref.items():
        row = dict(book=j, n=len(cost), method=k)
        if k.endswith(("_all", "_bound")):
            key = k.split("_")[0] + "_all"
            base, reference = ref[key]
            np.testing.assert_allclose(q["value"], reference["value"], rtol=0, atol=1e-10)
            row.update(
                problem="words",
                different=int(np.sum((base != a).any(1))),
                unresolved=0,
                loss=np.maximum(0, reference["value"] - q["value"]).sum(),
                gap=0.0,
                work=q["transitions"].sum(),
                peak=q["transitions"].max(),
                remaining=q["active"].sum(),
                root=q["upper"].sum() - q["value"].sum(),
            )
        else:
            base, check = ref["ideal"]
            value = check["initial"] if k == "linear" else q["value"]
            gap = np.full(len(a), np.inf) if k in ("local", "linear") else q["upper"] - q["value"]
            if k in ("ideal", "ideal_swap", "suffix", "frontier"):
                if (gap > 1.0e-9).any():
                    t = CLOCK()
                    _, rpt = solve(law, budget=2_000_000)
                    recovery = CLOCK() - t
                    print(
                        "extra",
                        j,
                        k,
                        recovery,
                        (rpt["upper"] > rpt["value"] + 1.0e-9).sum(),
                        flush=True,
                    )
                    log.append(
                        dict(book=j, n=len(cost), method=k + "_extra", repeat=0, seconds=recovery)
                    )
                if (check["upper"] < value - 1e-9).any() or (
                    q["upper"] < check["value"] - 1e-9
                ).any():
                    raise ArithmeticError("Incompatible lower and upper values")
            row.update(
                problem="sets",
                different=int(np.sum((np.sort(base, axis=1) != np.sort(a, axis=1)).any(1))),
                unresolved=int(np.sum(gap > 1e-9)),
                loss=np.maximum(0, check["value"] - value).sum(),
                gap=(gap.max() if k not in ("linear", "local") else None),
                work=q.get("nodes", np.zeros(1)).sum(),
                peak=q.get("nodes", np.zeros(1)).max(),
                remaining=q.get("retained", np.array([a.shape[0] * 512])).sum(),
                root=(q["root"] - value).sum() if k not in ("linear", "local") else None,
            )
        rows.append(row)
    return log, rows


def summary(data, stats):
    x = pd.DataFrame(data)
    y = pd.DataFrame(stats)
    out = []
    piv = x.pivot_table(index="book", columns="method", values="seconds", aggfunc="median")
    group = np.where(piv.index == 37, 35, piv.index)
    labels = np.unique(group, return_inverse=True)[1]
    sel = np.random.default_rng(156).integers(max(labels) + 1, size=(5000, max(labels) + 1))

    def sums(v):
        return np.bincount(labels, weights=v)[sel].sum(1)

    for method, group in y.groupby("method"):
        vs = "ideal" if group.problem.iloc[0] == "sets" else method.split("_")[0] + "_bound"
        a = piv[vs].to_numpy()
        b = piv[method].to_numpy()
        intervals = np.quantile(sums(b) / sums(a), [0.025, 0.975])
        out.append(
            dict(
                method=method,
                control=vs,
                n=group.n.sum(),
                seconds=b.sum(),
                base=a.sum(),
                ratio=b.sum() / a.sum(),
                lo=intervals[0],
                hi=intervals[1],
                different=group.different.sum(),
                miss=group.unresolved.sum(),
                gap=group.gap.max(),
                mean_loss=group.loss.sum() / group.n.sum(),
                mean_work=group.work.sum() / group.n.sum(),
                max_work=group.peak.max(),
                mean_active=group.remaining.sum() / group.n.sum(),
            )
        )
    return out


def run(part):
    config = json.loads(CHOICE.read_text())
    name = config["reader"].split("/")[0]
    print(part, name, flush=True)
    total, audit = [], []
    for j in titles(part):
        a, b = evaluate(j, name, PASSES)
        total += a
        audit += b
        print(j, round(sum(v["seconds"] for v in a), 2), flush=True)
    tag = f"completion_clock_{part}"
    write(tag + "_trials", total)
    write(tag + "_audit", audit)
    z = summary(total, audit)
    write(tag, z)
    print(pd.DataFrame(z).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("val", "test"))
    run(p.parse_args().part)

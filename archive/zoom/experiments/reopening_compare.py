"""Re-estimate the price-aware fixed envelope on each common article resample."""

import sys

import numpy as np

from src.frontier import upper

from .common import write
from .reopening_eval import DIR, METRICS

PRIMARY = (
    "faithful_3",
    "faithful_4",
    "faithful_2",
    "faithful_1.5",
    "reference_balanced_3",
    "practical_balanced_3",
    "reference_entry",
    "practical_entry",
    "point_law_winner",
    "point_law_path",
    "response_path",
    "response_winner",
    "blind_winner",
    "response_gold",
)
DIRECT = (
    "full",
    "faithful_3",
    "faithful_withheld",
    "blind_winner",
    "response_winner",
    "response_path",
    "response_gold",
    "law_winner",
    "law_path",
    "leader",
    "income",
    "rare",
    "practical_matching_full",
    "reference_balanced_3",
    "practical_simple",
    "reference_simple",
    "practical_withheld",
    "reference_direct",
    "practical_direct",
)
GRADE = (*METRICS, "balanced")


def ratios(w, data, den):
    result = {}
    for i, metric in enumerate(METRICS):
        k = 1 if metric.startswith("late") else (2 if metric.startswith("hard") else 0)
        tab = w @ np.ascontiguousarray(data[:, i].T)
        result[metric] = np.divide(
            tab, den[:, k : k + 1], out=np.full_like(tab, np.nan), where=den[:, k : k + 1] > 0.0
        )
    result["balanced"] = 0.6 * result["f1"] + 0.2 * result["late_f1"] + 0.2 * result["hard_f1"]
    return result


def estimate(diff):
    v = diff[1:]
    left, right, a, b = np.nanquantile(v, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
    return dict(diff=diff[0], lo=left, hi=right, adj_lo=a, adj_hi=b, nvalid=np.isfinite(v).sum())


def hull(w, prices, score, aim, allowed):
    pay = prices[:, allowed]
    y = score[:, allowed]
    if np.any(aim < pay.min(1, keepdims=True) - 1e-8):
        raise ValueError("An exact comparator is missing")
    valid = np.isfinite(y).all(1)
    result = np.full_like(aim, np.nan)
    meet = upper(pay[valid], y[valid], np.maximum(aim[valid], pay[valid].min(1, keepdims=True)))
    result[valid] = meet.value
    if w:
        ix = np.flatnonzero(allowed)
        details = list(zip(ix[meet.left[0]], ix[meet.right[0]], meet.weight[0], strict=True))
    else:
        details = []
    return result, details


def run(split, ns=5000):
    tag = "reopening_" + split
    with np.load(DIR / (tag + ".npz")) as f:
        group, policies, fix, base = [f[k] for k in ("groups", "values", "fixed", "keep")]
        names = f["methods"].tolist()
        rivals = f["names"].tolist()
    trials = len(group[0])
    rnd = np.random.default_rng(75556)
    draws = np.vstack(
        [np.ones(trials), rnd.multinomial(trials, np.full(trials, 1 / trials), size=ns)]
    )
    den = draws @ group.T
    tab = ratios(draws, policies, den)
    actual = []
    for k in names:
        for alt in DIRECT:
            if k == alt or alt not in names or (k not in PRIMARY and alt != "full"):
                continue
            ia, ib = names.index(k), names.index(alt)
            for metric, arr in tab.items():
                actual.append(
                    dict(
                        method=k,
                        base=alt,
                        metric=metric,
                        estimate=arr[0, ia],
                        reference=arr[0, ib],
                        **estimate(arr[:, ia] - arr[:, ib]),
                    )
                )
    plans = [i for i, k in enumerate(names) if k in PRIMARY or k.startswith("faithful_")]
    outputs = {}
    plan = {}
    for j in range(0, len(draws), 128):
        sl = slice(j, j + 128)
        control = ratios(draws[sl], fix, den[sl])
        for kind, index in (("reference", base), ("all", np.ones(len(base), bool))):
            for unit in ("tokens", "calls"):
                cost = tab[unit][sl][:, plans]
                for metric in ("match", "f1", "hit", "balanced", "late_f1", "hard_f1"):
                    if metric == "match" and kind == "all":
                        continue
                    ident = (kind, unit, metric)
                    if ident not in outputs:
                        outputs[ident] = []
                    values, info = hull(j == 0, control[unit], control[metric], cost, index)
                    if not j:
                        plan[ident] = info
                    outputs[ident].append(values)
        if j % 1024 == 0:
            print(split, j, flush=True)
    records = []
    for key, items in outputs.items():
        kind, unit, metric = key
        ref = np.vstack(items)
        for loc, idx in enumerate(plans):
            a, b, u = plan[key][loc]
            val = tab[metric][:, idx]
            d = estimate(val - ref[:, loc])
            record = dict(
                method=names[idx],
                pool=kind,
                cost=unit,
                metric=metric,
                arms=base.sum() if kind == "reference" else len(base),
                spend=tab[unit][0, idx],
                score=val[0],
                control=ref[0, loc],
                left=rivals[a],
                right=rivals[b],
                weight=u,
                **d,
            )
            records.append(record)
            if (
                unit == "calls"
                and metric in ("match", "f1")
                and kind == "reference"
                and names[idx] == "faithful_3"
            ):
                print(
                    split,
                    metric,
                    *[round(record[g], 5) for g in ("score", "control", "diff", "lo", "hi")],
                    flush=True,
                )
    if ns == 5000:
        write(tag + "_diff", actual)
        write(tag + "_hull", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("check", "test", "adv", "smoke")
        run("check", 20) if job == "smoke" else run(job)

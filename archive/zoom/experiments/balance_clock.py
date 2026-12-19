"""Conditional timings of the moment equation and cost of keeping a uniform step count."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.balance import METHODS, integrate
from src.data import OUT, RESULTS
from src.display_set import prefix, solve

from .balance_eval import Reader, distribution, predicted, rank
from .common import write
from .hop_data import titles

TOL = 1.0e-5
PASSES = 3
CHOICE = OUT / "balance-clock.json"
CLOCK = time.perf_counter


def schedules(fixed):
    specs = {k: (k, 1024, TOL) for k in METHODS}
    specs.update({f"tol_{v}": ("accelerated", 1024, v) for v in (1e-2, 1e-3, 1e-8)})
    specs["fixed"] = ("accelerated", fixed, 0.0)
    for k in (0, 1, 4, 8, 12, 16, 24):
        specs[f"steps_{k}"] = ("accelerated", k, 0.0)
    for k in (1, 4, 8, 16, 32):
        specs[f"plain_{k}"] = ("unit", k, 0.0)
    return specs


def timed(call):
    t = CLOCK()
    value = call()
    return value, CLOCK() - t


def evaluate(reader, j, fixed):
    _, law, target, _ = distribution(reader, j)
    actions = schedules(fixed)
    rng = np.random.default_rng(3491 + j)
    # Load both native libraries before entering the timed section.
    p = integrate(law, target, "accelerated", limit=1)
    solve(p.apply(law, target), budget=0)
    ref = integrate(law, target, "accelerated", tol=1e-8)
    gold = ref.apply(law, target)
    choice, proof = solve(gold)
    order = rank(target.share)
    rows = []
    for b in range(PASSES):
        (data, _, _, measure), _ = timed(lambda: distribution(reader, j))
        assert len(data[0]) == len(choice)
        for label in rng.permutation(list(actions)):
            name, steps, tol = actions[label]
            if b and label in ("unit", "quarter"):
                continue
            pp, seconds = timed(
                lambda name=name, steps=steps, tol=tol: integrate(law, target, name, steps, tol)
            )
            final, finish = timed(lambda pp=pp: pp.apply(law, target))
            (pick, info), search = timed(lambda final=final: solve(final))
            incumbent = predicted(gold, prefix(pick, order))["reward"]
            lost = proof["value"] - incumbent
            err = pp.report["bound"] + ref.report["bound"] + info["upper"] - info["value"]
            if np.any(lost > err + 1.0e-9):
                raise ArithmeticError("Display bound violated")
            miss = pp.report["bound"] > TOL
            same = (np.sort(pick, axis=1) == np.sort(choice, axis=1)).all(1)
            rows.append(
                dict(
                    book=j,
                    n=len(pick),
                    method=label,
                    repeat=b,
                    program=name,
                    limit=steps,
                    tol=tol,
                    load=measure["open"],
                    posterior=measure["compute"],
                    solve=seconds,
                    finish=finish,
                    search=search,
                    prescored=measure["compute"] + seconds + finish + search,
                    field=seconds + finish + search,
                    steps=int(pp.report["steps"].sum()),
                    max_steps=int(pp.report["steps"].max()),
                    calls=int(pp.report["calls"].sum()),
                    rejected=int(pp.report["rejected"].sum()),
                    max_peak=pp.report["maximum"].max(),
                    max_l1=pp.report["l1"].max(),
                    change=int((~same).sum()),
                    loss=lost.mean(),
                    worst=lost.max(),
                    miss=int(miss.sum()),
                    worst_bound=pp.report["bound"].max(),
                    worst_objective_increase=pp.report["violation"].max(),
                    no_search=int((info["upper"] > info["value"] + 1e-9).sum()),
                    tight_miss=int((ref.report["bound"] > 1e-8).sum()),
                )
            )
        if b == 0:
            print(j, "first repetition", round(sum(v["solve"] for v in rows), 3), flush=True)
    return rows


def summary(raw):
    a = pd.DataFrame(raw)
    mid = a.groupby(["method", "book"], as_index=False).median(numeric_only=True)
    out = []
    base = mid[mid.method == "accelerated"].sort_values("book")
    ids = np.where(base.book == 37, 35, base.book)
    inv = np.unique(ids, return_inverse=True)[1]
    sel = np.random.default_rng(19861).integers(max(inv) + 1, size=(5000, max(inv) + 1))

    def sums(v):
        return np.bincount(inv, weights=v)[sel].sum(1)

    for name, p in mid.groupby("method"):
        x = p.sort_values("book")
        np.testing.assert_array_equal(x.book, base.book)
        total = x.n.sum()
        v = dict(
            method=name,
            n=int(total),
            books=len(x),
            miss=int(x.miss.sum()),
            tight_miss=int(x.tight_miss.sum()),
            search_miss=int(x.no_search.sum()),
            max_bound=x.worst_bound.max(),
            max_l1=x.max_l1.max(),
            max_peak=x.max_peak.max(),
            change=int(x.change.sum()),
            loss=(x.n * x.loss).sum() / total,
            worst=x.worst.max(),
            mean_steps=x.steps.sum() / total,
            max_steps=int(x.max_steps.max()),
            calls=x.calls.sum() / total,
            rejected=x.rejected.sum() / total,
            increase=x.worst_objective_increase.max(),
        )
        for key in ("solve", "field", "prescored"):
            v[key] = x[key].sum()
            v[key + "_ratio"] = x[key].sum() / base[key].sum()
            v[key + "_lo"], v[key + "_hi"] = np.quantile(
                sums(x[key]) / sums(base[key]), [0.025, 0.975]
            )
        out.append(v)
    return out


def run(part):
    if part not in ["val", "test"]:
        raise ValueError("Check phase")
    if part == "val":
        data = pd.read_csv(RESULTS / "balance_val_work.csv")
        fixed = int(data[data.method == "full_both"].steps_max.max())
        CHOICE.write_text(
            json.dumps(dict(fixed=fixed, source="full_both", tol=TOL), indent=2) + "\n"
        )
    else:
        fixed = json.loads(CHOICE.read_text())["fixed"]
    batch = []
    reader = Reader("full_both")
    tag = f"balance_clock_{part}"
    for j in titles(part):
        batch.extend(evaluate(reader, j, fixed))
        write(tag + "_trials", batch)
    overview = summary(batch)
    write(tag, overview)
    print(
        pd.DataFrame(overview)[
            [
                "method",
                "n",
                "miss",
                "max_bound",
                "change",
                "mean_steps",
                "max_steps",
                "solve",
                "solve_ratio",
                "prescored_ratio",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])

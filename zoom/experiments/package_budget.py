"""Time the set-distribution solver, including attempted widening and issuance of the bound."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.package_limits import measure, refine
from src.package_orders import law, solve

from .common import write
from .hop_data import HOME, chapter, titles
from .hop_eval import Evidence
from .hop_fit import gather
from .package_order import CHOICE, LEVELS, anchors, labels_with_ids, sorted_by, view

WIDTHS = tuple(range(8, 19, 2))
TOL = (0.001, 0.005, 0.01, 0.02, 0.05)


def solve_policy(u, pair, setting, width=18, mode="pairs", eps=0.01, schedule=WIDTHS, counts=False):
    alpha, temp, frac = [setting[k] for k in ("alpha", "temp", "coverage")]
    start = time.perf_counter()
    if mode == "scipy":
        dist = law(u, pair, alpha, temp)
    else:
        obj = measure(u, pair, alpha, temp, second=(mode == "pairs"))
        dist = obj.dist
    rank = sorted_by(dist.fractional)
    ready = time.perf_counter()
    seq = rank.copy()
    work = np.zeros(len(rank))
    size = np.zeros(len(rank))
    achieved = np.zeros(len(rank))
    upper = np.ones(len(rank))
    steps = np.zeros(len(rank))
    fine = 0
    live = np.arange(len(rank))
    fixed = mode in ("scipy", "native")
    for m in (width,) if fixed else schedule:
        if not len(live) or mode == "marginal":
            break
        partial = dist if fixed else obj.rows(live).dist
        columns = rank[live, :m]
        w = view(m)
        ans = solve(u[live], pair[live], partial, alpha, temp, columns, frac, w)
        ceiling = (
            refine(ans, obj.rows(live), columns, LEVELS, frac) if mode == "pairs" else ans.upper
        )
        candidate = ans.achieved @ w / w.sum()
        bound = ceiling @ w / w.sum()
        if counts and m == schedule[-1]:
            from src.package_count import outside_counts

            for i in np.flatnonzero(bound - candidate > eps - 1.0e-11):
                j = live[i]
                cap = outside_counts(
                    u[j : j + 1],
                    pair[j : j + 1],
                    obj.rows([j]).dist,
                    columns[i],
                    alpha,
                    temp,
                    frac,
                    ans.best[i],
                    LEVELS,
                )
                bound[i] = np.minimum(cap, ceiling[i]) @ w / w.sum()
                fine += 1
        work[live] += 2**m
        size[live] = m
        steps[live] += 1
        mask = live[candidate >= achieved[live]]
        seq[mask, :m] = ans.selected[candidate >= achieved[live]]
        # When tied, retain the most recent optimum. All paths are admissible.
        achieved[live] = np.maximum(achieved[live], candidate)
        upper[live] = np.minimum(upper[live], bound)
        assert np.all(upper[live] >= achieved[live] - 1.0e-10)
        live = live[(upper[live] - achieved[live]) > eps - 1.0e-11]
    done = time.perf_counter()
    assert np.array_equal(np.sort(seq, axis=1), np.sort(rank, axis=1))
    gap = np.maximum(0.0, upper - achieved)
    rate = gap <= eps - 1.0e-11
    if mode == "marginal":
        gap[:] = achieved[:] = np.nan
        rate[:] = False
    return (
        seq,
        dict(
            tolerance=eps,
            possible=float(rate.mean()),
            **({"counts": fine} if counts else {}),
            gap=gap.mean(),
            reward=achieved.mean(),
            visits=steps.mean(),
            states=work.mean(),
            width=size.mean(),
            posterior=ready - start,
            solve=done - ready,
            seconds=done - start,
            **{f"stop_{m}": (size == m).sum() for m in (WIDTHS if fixed else schedule)},
        ),
        gap,
        achieved,
    )


def policies():
    rules = {"marginal": dict(mode="marginal"), "original": dict(mode="scipy", width=16)}
    rules.update({f"fixed_{m}": dict(mode="native", width=m) for m in WIDTHS})
    for method in ("marginals", "pairs"):
        for tolerance in TOL:
            rules[f"{method}_{tolerance:g}"] = dict(mode=method, eps=tolerance)
    return rules


def run(split):
    cfg = json.loads(CHOICE.read_bytes())["selected"]
    jobs = policies()
    logs = []
    start = time.perf_counter()
    for j in titles(split):
        idx, u, edges = anchors(j)
        pair = edges[cfg["pair"]]
        truth = Evidence(chapter(j), labels_with_ids(j))
        with np.load(HOME / f"package-{j}.npz") as f:
            old = f["pure_nested"]
        records = {}
        rng = np.random.default_rng(37419 + j)
        for tag in rng.permutation(list(jobs)):
            order, summary, gap, reward = solve_policy(u, pair, cfg, **jobs[tag])
            docs = gather(idx, order)
            observed = truth.evaluate(docs)
            records[tag] = dict(
                method=tag,
                book=j,
                n=len(idx),
                **summary,
                **{f"all{k}": r["complete"].mean() for k, r in observed.items()},
                words=observed[8]["words"].mean(),
                same_set=np.mean(
                    np.all(np.sort(old[:, :8], axis=1) == np.sort(docs[:, :8], axis=1), axis=1)
                ),
                exact_order=np.mean(np.all(old[:, :8] == docs[:, :8], axis=1)),
                upper=gap + reward,
                objective=reward,
            )
        records_best = records["fixed_18"]["objective"]
        for name, row in records.items():
            cap = row.pop("upper")
            row.pop("objective")
            if name != "marginal":
                assert np.all(cap >= records_best - 1.0e-9)
            logs.append(row)
        print(split, j, len(idx), round(time.perf_counter() - start, 1), flush=True)
    tag = f"hop_budget_{split}"
    write(tag + "_by_book", logs)
    table = []
    for name, g in pd.DataFrame(logs).groupby("method"):
        values = dict(method=name, n=g.n.sum(), tolerance=float(g.tolerance.iloc[0]))
        for col in g.columns:
            if col in ("method", "book", "n", "tolerance"):
                continue
            if col.startswith("stop_") or col in ("seconds", "solve", "posterior"):
                values[col] = g[col].sum()
            elif col.startswith("all") or col == "words":
                values[col] = g[col].mean()
            else:
                values[col] = np.average(g[col], weights=g.n)
        table.append(values)
        print(
            name,
            round(values["seconds"], 3),
            round(values["possible"], 4),
            round(values["all8"], 5),
        )
    write(tag, table)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)

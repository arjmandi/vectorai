"""Control the trade between a nested answer, a price field and integer optimality."""

import json
import sys
import time
from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.data import OUT
from src.package_orders import law, solve

from .common import write
from .hop_data import HOME, chapter, labels, titles
from .hop_eval import Evidence, compare
from .hop_fit import gather, predicted
from .topic_rank import results as topic_ranks

CHOICE = OUT / "package_order.json"
LEVELS = (1, 3, 5, 8)
LIMIT = 16


def anchors(j):
    ids, local = predicted("local", j)
    with np.load(HOME / f"pairs-{j}.npz") as f:
        assert np.array_equal(f["ids"], ids)
        edges = {}
        left, right = np.triu_indices(ids.shape[1], 1)
        for tag in ("basic", "links"):
            a = np.zeros((*ids.shape, ids.shape[1]))
            a[:, left, right] = a[:, right, left] = f[tag]
            edges[tag] = a
    return ids, local, edges


def exchange(unary, pair):
    """Common alternatives to an explicit posterior over all four sizes."""
    a = np.where(np.eye(unary.shape[1], dtype=bool)[None], -np.inf, pair)
    return dict(max=a.max(2), soft=logsumexp(a, axis=2), combine=unary + 0.5 * logsumexp(a, axis=2))


def sorted_by(x):
    return np.argsort(-x, axis=1, kind="stable")


def view(weights, amount=1.0):
    return np.array([amount if k in LEVELS else 0.0 for k in range(weights + 1)])


def apply(unary, pair, alpha, temp, coverage, m=LIMIT, dist=None):
    if dist is None:
        dist = law(unary, pair, alpha, temp)
    base = sorted_by(dist.fractional)
    cols = base[:, :m]
    weights = view(m)
    plan = solve(unary, pair, dist, alpha, temp, cols, coverage, weights)

    def with_rest(a):
        return np.column_stack([a, base[:, m:]])

    order = dict(
        marginal=base,
        mark=sorted_by(dist.marked),
        field=with_rest(plan.continuous),
        nested=with_rest(plan.selected),
    )
    bits = plan.independent[:, 8, None]
    inside = (bits & (1 << np.arange(m))) != 0
    assert np.all(inside.sum(1) == 8)
    xy = np.argsort(~inside, axis=1, kind="stable")
    order["eight"] = with_rest(gather(cols, xy))
    achieved = plan.achieved @ weights / weights.sum()
    best = plan.best @ weights / weights.sum()
    upper = plan.upper @ weights / weights.sum()
    metrics = dict(
        kept=plan.retained,
        predicted=achieved,
        independent=best,
        nesting_gap=best - achieved,
        bound=upper - achieved,
        possible=plan.levels[:, 8].astype(float),
        at8=plan.achieved[:, 8],
        degree8=plan.best[:, 8],
        outside8=plan.upper[:, 8] - plan.best[:, 8],
    )
    return order, metrics


def grid():
    for method, alpha, temp in product(("links", "basic"), (0.5, 1.0), (0.6, 1.0, 1.4)):
        yield dict(pair=method, alpha=alpha, temp=temp)
    for temp in (0.6, 1.0, 1.4):
        yield dict(pair="basic", alpha=0.0, temp=temp)


def inspect(j, selection=None):
    """No label arguments inside the search code."""
    idx, unary, edges = anchors(j)
    output = {"independent_unary": sorted_by(unary)}
    records = {}
    for key, pair in edges.items():
        for name, value in exchange(unary, pair).items():
            output[f"{key}_{name}"] = sorted_by(value)
    cfgs = list(grid()) if selection is None else [selection]
    for pos, cfg in enumerate(cfgs):
        tag = cfg["pair"]
        alpha, temp = cfg["alpha"], cfg["temp"]
        pair = edges[tag]
        t0 = time.perf_counter()
        dist = law(unary, pair, alpha, temp)
        lawtime = time.perf_counter() - t0
        for frac in [0.0, 0.5]:
            start = time.perf_counter()
            arm, metrics = apply(unary, pair, alpha, temp, frac, dist=dist)
            solver = time.perf_counter() - start
            label = (
                f"p{pos}_{int(frac * 10)}" if selection is None else ("hybrid" if frac else "pure")
            )
            for name, ids in arm.items():
                output[f"{label}_{name}"] = ids
            records[label] = dict(
                **{k: float(v.mean()) for k, v in metrics.items()},
                pair=tag,
                alpha=alpha,
                temp=temp,
                fraction=frac,
                book=j,
                n=len(idx),
                law_seconds=lawtime,
                solve_seconds=solver,
            )
    result = {name: gather(idx, ids) for name, ids in output.items()}
    for name, array in result.items():
        assert np.array_equal(np.sort(array, axis=1), np.sort(idx, axis=1)), name
    return result, records


def select():
    raw = []
    stats = []
    start = time.perf_counter()
    for j in titles("val"):
        scores, logs = inspect(j)
        truth = Evidence(chapter(j), labels_with_ids(j))
        for name, items in scores.items():
            r = truth.evaluate(items)
            raw.append(
                dict(
                    book=j,
                    method=name,
                    **{f"at{k}": r[k]["complete"].mean() for k in LEVELS},
                    fraction=r[8]["fraction"].mean(),
                    words=r[8]["words"].mean(),
                )
            )
        stats.extend(dict(method=k, **v) for k, v in logs.items())
        print("checked", j, len(scores), round(time.perf_counter() - start, 1), flush=True)
    write("hop_package_val_raw", raw)
    write("hop_package_val_solve", stats)
    ranking = []
    for name in sorted({z["method"] for z in raw}):
        rows = [z for z in raw if z["method"] == name]
        ranking.append(
            dict(
                method=name, **{k: float(np.mean([v[k] for v in rows])) for k in list(rows[0])[2:]}
            )
        )
    ranking.sort(key=lambda r: r["at8"], reverse=True)
    write("hop_package_val", ranking)
    # Choose the nested solver by the same primary depth. Also keep the best direct rule.
    best = next(v for v in ranking if v["method"].endswith("_nested"))
    method = best["method"]
    pos, frac, _ = method.split("_")
    chosen = dict(**list(grid())[int(pos[1:])], coverage=int(frac) / 10)
    direct = next(v for v in ranking if not v["method"].startswith("p"))
    result = dict(
        selected=chosen,
        name=("hybrid" if chosen["coverage"] else "pure") + "_nested",
        val=best["at8"],
        direct=direct["method"],
        direct_val=direct["at8"],
    )
    CHOICE.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def labels_with_ids(j):
    q = labels(j)
    q["aligned"] = q["strict"] = [[i] for i in range(len(chapter(j)["docs"]))]
    return q


def evaluate(split):
    plan = json.loads(CHOICE.read_bytes())
    logs = []

    def extra(j):
        a, b = inspect(j, plan["selected"])
        logs.extend(dict(method=k, **v) for k, v in b.items())
        a.update(topic_ranks(j, "hop"))
        np.savez(HOME / f"package-{j}.npz", **a)
        return a

    compare(
        "hop",
        split,
        "packages",
        extra=extra,
        verify=(plan["name"], plan["direct"], "mixed_topic", "local"),
    )
    write("hop_package_" + split + "_detail", logs)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            evaluate(job)

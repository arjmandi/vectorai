"""Clustered paired comparisons and a fixed-mixture adversary with optional unused work."""

import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.two_oracle import frontier

from .common import write
from .fact_targets import CHEAP, DEEP
from .two_stats import draw

M = 9


@lru_cache(maxsize=192)
def load(name, job, key):
    if job == "previous":
        with np.load(RESULTS / f"twowiki_{name[:3]}_metrics.npz") as f:
            return ("learned",), f["score/learned/" + key.removeprefix("sp_")][:, None]
    with np.load(RESULTS / f"fact_{name}_{job}_scores.npz") as f:
        return tuple(f["methods"].tolist()), f[key]


def series(name, method, key):
    job, part = method.split("/")
    labels, x = load(name, job, key)
    return x[:, labels.index(part)]


def resample(block, unit, seed, n):
    _, codes, count = np.unique(unit, return_inverse=True, return_counts=True)
    total = np.zeros((len(count), block.shape[1] + 1))
    np.add.at(total, codes, np.column_stack([np.ones(len(block)), block]))
    yield from draw(total, seed, n=n)


def best(cost, quality, target, info=False):
    """Fixed policies can waste excess budget. Also expose exact spending."""
    value, a, b, w = frontier(cost, quality, target, True)
    allowed = np.where(cost <= target[:, None], quality, -np.inf)
    c = np.argmax(allowed, axis=1)
    idle = allowed[np.arange(len(c)), c]
    choose = idle > value
    result = np.maximum(value, idle)
    if not info:
        return result
    return result, value, np.where(choose, c, a), np.where(choose, c, b), np.where(choose, 0.0, w)


def fixed_arrays(name, metric):
    labels, x = load(name, "discount", "work")
    cols = [i for i, k in enumerate(labels) if k.startswith("fixed_")]
    if len(cols) != 64:
        raise ValueError("Check number of fixed policies")
    order, y = load(name, "discount", metric)
    if order != labels:
        raise ValueError("Inconsistent policies")
    return [labels[i] for i in cols], x[:, cols], y[:, cols]


def policies(name):
    labels, x = load(name, "discount", "work")
    total = series(name, "discount/all", "work").sum()
    rows = []
    for metric in (
        "em",
        "f1",
        "sp_em",
        "sp_f1",
        "position",
        "evi_em",
        "joint_em",
        "joint_f1",
        "bound",
    ):
        choices, cost, quality = fixed_arrays(name, metric)
        c = cost.mean(axis=0, keepdims=True)
        v = quality.mean(axis=0, keepdims=True)
        for i, k in enumerate(labels):
            if k.startswith("fixed_"):
                continue
            target = x[:, i].mean(keepdims=True)
            optimum, exact, a, b, w = best(c, v, target, True)
            used = (1 - w[0]) * c[0, a[0]] + w[0] * c[0, b[0]]
            y = series(name, "discount/" + k, metric)
            rows.append(
                dict(
                    name=name,
                    method=k,
                    metric=metric,
                    n=len(x),
                    work=x[:, i].sum(),
                    fraction=x[:, i].sum() / total,
                    possible=total,
                    opened=series(name, "discount/" + k, "opened").sum(),
                    result=y.mean(),
                    benchmark=optimum[0],
                    exact=exact[0],
                    advantage=y.mean() - optimum[0],
                    low=choices[a[0]],
                    high=choices[b[0]],
                    mix=w[0],
                    used=used * len(y),
                )
            )
    write(f"fact_{name}_frontier", rows)


def pairs(part):
    rows = []

    def pair(method, base, metric, main=False):
        for k in metric.split():
            rows.append((method, base, k, main))

    if part in ("complete", "early"):
        job = "final/" if part == "complete" else "small/"
        joint = "combine/" if part == "complete" else "joint/"
        names = (64, 128) if part == "complete" else (64,)
        for w in names:
            u = f"flow{w}-4"
            v = f"local{w}-4"
            pair(job + u, job + v, "position", True)
            pair(job + u, job + v, "f1 em sp_em evi_em joint_em")
            pair(job + u + "_prior", job + v + "_prior", "position em sp_em evi_em joint_em")
            pair(joint + u + "_anchor", joint + v + "_anchor", "em sp_em joint_em")
            if part == "complete":
                pair(f"third/flow{w}-3", f"third/local{w}-3", "position em sp_em evi_em joint_em")
        pair(joint + CHEAP + "_independent", joint + "static_independent", "sp_em", True)
        if part == "complete":
            pair(joint + CHEAP + "_independent", "previous/learned", "sp_em", True)
            pair(job + CHEAP, job + DEEP, "position em f1 sp_em evi_em joint_em")
            pair(job + CHEAP + "_prior", job + DEEP + "_prior", "em f1 sp_em sp_f1 evi_em joint_em")
            pair(job + DEEP, job + "line-3", "position em sp_em evi_em joint_em")
            pair(joint + DEEP + "_independent", joint + "line-3_independent", "sp_em sp_f1")
            pair("sets/sets", job + DEEP + "_prior", "em f1 sp_em evi_em joint_em")
        pair(job + CHEAP + "_prior", job + CHEAP, "position em sp_em evi_em joint_em")
        pair(job + CHEAP + "_prior", job + CHEAP + "_original", "evi_em joint_em")
        pair(job + CHEAP, job + CHEAP + "_naive", "em f1")
        pair("sets/sets", "sets/single", "joint_em", True)
        pair("sets/sets", "localsets/sets", "joint_em", True)
        for target in (
            "sets/first",
            "sets/single",
            "localsets/sets",
            "sets/short",
            "sets/sets_independent",
            "sets/sets_expand",
            job + CHEAP + "_prior",
        ):
            pair("sets/sets", target, "position em f1 sp_em sp_f1 evi_em bound")
        pair("direct/shortcut_alias", "direct/average", "title em sp_em evi_em joint_em")
        pair("integral/fast", "integral/direct", "em f1 sp_em evi_em joint_em")
        pair("integral/fast_prior", "integral/direct_prior", "em f1 sp_em evi_em joint_em")
        for method in ("n1", "n4", "n16", "n256", "n4096", "analytic"):
            pair("curve_flow64_4/" + method, "curve_flow64_4/direct", "em position sp_em joint_em")
    if part in ("complete", "adaptive"):
        for ref in ("none", "all", "confidence_5", "mass_5", "risk_5", "gain_5", "repairs_5"):
            pair("discount/joint_5", "discount/" + ref, "joint_em", ref in ("all", "confidence_5"))
            pair("discount/joint_5", "discount/" + ref, "position em f1 sp_em evi_em")
    return rows


def ordinary(name, part="complete", n=5000):
    cases = pd.read_csv(RESULTS / f"fact_{name}_cases.csv")
    comparison = pairs(part)
    if not comparison:
        raise ValueError("Missing contrasts")
    diffs = []
    records = []
    for method, baseline, key, primary in comparison:
        left = series(name, method, key)
        right = series(name, baseline, key)
        x = left - right
        diffs.append(x)
        records.append(
            dict(
                name=name,
                primary=int(primary),
                method=method,
                base=baseline,
                metric=key,
                result=left.mean(),
                reference=right.mean(),
                delta=x.mean(),
                higher=int((x > 0).sum()),
                lower=int((x < 0).sum()),
            )
        )
    values = np.column_stack(diffs)
    stats = []
    for unit, idx in (("linked", cases.component.to_numpy()), ("questions", np.arange(len(cases)))):
        _, counts = np.unique(idx, return_counts=True)
        raw = np.vstack(list(resample(values, idx, 62842, n)))
        plain, large = 0.025, 0.025 / M
        quantile = np.quantile(raw, [plain, 1 - plain, large, 1 - large], axis=0)
        for j, r in enumerate(records):
            lo, hi, a, b = quantile[:, j]
            stats.append(
                dict(
                    **r,
                    unit=unit,
                    n=len(idx),
                    groups=len(counts),
                    largest=counts.max(),
                    samples=n,
                    low=lo,
                    high=hi,
                    adjusted_low=a,
                    adjusted_high=b,
                )
            )
    write(f"fact_{name}_{part}_effects", stats)
    for r in stats:
        if r["unit"] == "linked" and r["primary"]:
            print(
                name,
                r["metric"],
                r["method"],
                r["base"],
                *[round(100 * r[t], 3) for t in ("delta", "adjusted_low", "adjusted_high")],
                flush=True,
            )


def boundary(name, n=5000):
    cases = pd.read_csv(RESULTS / f"fact_{name}_cases.csv")
    results = []
    for method, metric in (
        ("joint_5", "joint_em"),
        ("joint_5", "position"),
        ("joint_5", "em"),
        ("joint_5", "sp_em"),
        ("risk_5", "joint_em"),
        ("confidence_5", "joint_em"),
    ):
        main = method == "joint_5" and metric == "joint_em"
        _, cost, value = fixed_arrays(name, metric)
        work = series(name, "discount/" + method, "work")
        scores = series(name, "discount/" + method, metric)
        matrix = np.column_stack([work, scores, cost, value])

        def change(block):
            z = best(block[:, 2:66], block[:, 66:], block[:, 0])
            return block[:, 1] - z

        point = change(matrix.mean(axis=0, keepdims=True))[0]
        for unit, idx in (
            ("linked", cases.component.to_numpy()),
            ("questions", np.arange(len(cases))),
        ):
            draws = np.concatenate([change(a) for a in resample(matrix, idx, 66131, n)])
            lo, hi, a, b = np.quantile(draws, [0.025, 0.975, 0.025 / M, 1 - 0.025 / M])
            results.append(
                dict(
                    name=name,
                    primary=int(main),
                    unit=unit,
                    method=method,
                    metric=metric,
                    n=len(idx),
                    samples=len(draws),
                    result=scores.mean(),
                    base=scores.mean() - point,
                    delta=point,
                    low=lo,
                    high=hi,
                    adjusted_low=a,
                    adjusted_high=b,
                )
            )
            if unit == "linked":
                print(
                    name,
                    method,
                    metric,
                    round(100 * point, 4),
                    round(100 * a, 4),
                    round(100 * b, 4),
                    flush=True,
                )
    write(f"fact_{name}_static_effects", results)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        ordinary(job, sys.argv[1])
        if sys.argv[1] in ("complete", "adaptive"):
            policies(job)
            boundary(job)
        load.cache_clear()

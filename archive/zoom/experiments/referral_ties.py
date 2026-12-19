"""Accuracy of pre-existing rules independent of the corpus's label-sorted row order."""

from csv import DictReader

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import RESULTS
from src.edge_data import digest
from src.referral import BUDGETS, MAIN, METHODS, PRIMARY, SIMPLE, allocation
from src.referral_bound import envelope
from src.referral_grade import blend, inspect, paired, score
from src.referral_ties import allocations, diagnosis, digest_order, extremes, gains
from src.vertex_study import verify

from .common import write
from .referral_fit import NETS, examples
from .referral_grade import requests, truth


def ranks(orders):
    x = examples("valid")
    values = {name: x["simple"][:, i] for i, name in enumerate(SIMPLE)}
    with (RESULTS / "referral_fits.csv").open() as f:
        for row in DictReader(f):
            name = row["model"]
            path = NETS / f"{name}.cbm"
            if digest(path) != row["sha256"]:
                raise ValueError("Check saved rules")
            model = CatBoostRegressor() if name == "surplus" else CatBoostClassifier()
            model.load_model(str(path))
            if name == "surplus":
                values[name] = model.predict(x[name], thread_count=1)
            else:
                values[name] = model.predict_proba(x[name], thread_count=1)[:, 1]
    if set(values) != set(orders) or not all(
        np.array_equal(orders[k], np.argsort(-values[k], kind="stable")) for k in orders
    ):
        raise ArithmeticError("Frozen policies changed")
    return values


def main():
    for key in ("GRADE", "REPLAY", "TIEPLAN", "TIECODE"):
        verify("REFERRAL-" + key + ".sha256")
    data, surfaces, orders, local, specialist, first, second = requests()
    values = ranks(orders)
    n = len(data)
    main = allocation(n, PRIMARY)
    keys = digest_order(data)
    reversal = np.arange(n - 1, -1, -1)
    if not np.array_equal(keys[reversal], digest_order(data[::-1])):
        raise ValueError("Row-order dependence")
    draws = np.random.default_rng(10843).permutation(n)
    rev = draws.argsort()
    alt = digest_order([data[i] for i in draws])
    charges = {}
    for m in METHODS:
        for budget in BUDGETS:
            k = allocation(n, budget)
            plans = allocations(values[m], k, keys)
            if not np.array_equal(
                plans["digest"], allocations(values[m][draws], k, alt)["digest"][rev]
            ):
                raise ArithmeticError("Different selections under permutation")
            charges[m, k] = plans
    gold, groups, views = truth(data)
    multi = views["multi"]
    sizes = np.minimum(2, list(map(len, gold)))
    if not np.array_equal(sizes, np.repeat([2, 0, 1], 653)):
        raise ValueError("Validation composition changed")
    mat, _ = inspect(surfaces, gold, local, specialist)
    a, b = mat[:2, 1]
    x, y = a[:, :3].astype(int), b[:, :3].astype(int)
    curve = envelope(x, y)
    h, d = curve.hits[main], curve.denominator[main]
    g = gains(x, y, h, d)
    if (g > 0).sum() > main or (d * x[:, 0].sum() - h * x[:, 1:].sum()) + g[g > 0].sum() != 0:
        raise ArithmeticError("Maximum needs a different decomposition")
    tie, quality, breakdown, pairs = [], [], [], []
    comparisons = {
        mode: dict(local=x, specialist=y, random=blend(x, y, np.full(n, main / n)))
        for mode in ("index", "digest", "expected")
    }
    for (method, k), plans in charges.items():
        ext = extremes(x, y, values[method], k)
        meta = dict(
            method=method,
            k=k,
            unique=len(np.unique(values[method])),
            changed=np.count_nonzero(plans["digest"] != plans["index"]) // 2,
            **ext,
        )
        for mode, w in plans.items():
            tmp = score(a, b, w, views["expanded"], first, second, multi)
            if not ext["low"] - 1e-10 <= tmp["em_f1"] <= ext["high"] + 1e-10:
                raise ArithmeticError("Invalid quality bounds")
            tie.append(dict(**meta, mode=mode, **tmp))
            if k == main:
                comparisons[mode][method] = blend(x, y, w)
                row = diagnosis(a, b, g, w, views["expanded"], (h, d))
                if (
                    abs(2 * (row["missed"] + row["spent"]) / (d * row["total_d"]) - row["gap"])
                    > 1e-10
                ):
                    raise ArithmeticError("Regret mismatch")
                breakdown.append(dict(method=method, mode=mode, **row))
    for mode, c in comparisons.items():
        group = paired(c["multiple"], {k: c[k] for k in MAIN}, groups)
        for r in group:
            pairs.append(dict(mode=mode, **r))
    with (RESULTS / "referral_pairs.csv").open() as f:
        for old, row in zip(DictReader(f), pairs[:6], strict=True):
            if any(str(row[k]) != v for k, v in old.items()):
                raise ArithmeticError("First grade changed")
    w = charges["multiple", main]["digest"].astype(bool)
    for name, ids in dict(
        all=views["expanded"],
        multi=multi,
        chosen_multi=w & multi,
        other_multi=~w & multi,
        other=~multi,
    ).items():
        for label, p in dict(
            local=np.zeros(n),
            specialist=np.ones(n),
            perfect_type=multi.astype(float) * main / multi.sum(),
            all_multi=multi.astype(float),
            primary=w.astype(float),
            perfect_gain=(g > 0).astype(float),
        ).items():
            summary = score(a, b, p, ids, first, second, multi)
            log = diagnosis(a, b, g, p, ids, (h, d))
            quality.append(
                dict(
                    view=name,
                    rule=label,
                    **summary,
                    good=log["selected_good"],
                    bad=log["selected_bad"],
                    neutral=log["selected_neutral"],
                )
            )
    write("referral_boundary", tie)
    write("referral_robust", pairs)
    write("referral_gains", breakdown)
    write("referral_type", quality)
    print("verified", len(tie), len(pairs), len(breakdown), len(quality), flush=True)


if __name__ == "__main__":
    main()

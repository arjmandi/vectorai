"""Compute realized prices only after sealing all histories of requested replies."""

import numpy as np

from src.surplus import PRICES, PRIMARY, RULES, area, gains
from src.surplus_grade import frontier, limits, minimum, normalizer, summary, tied
from src.vertex_study import verify

from .common import write
from .damage_inputs import records
from .jury_choose import observed, sequence
from .jury_fit import data_for, truth
from .jury_inputs import PANELS
from .surplus_apply import policy
from .surplus_fit import paths
from .surplus_scores import HOME, fingerprint


def displays(panel, data, y):
    info = {v["key"]: v for v in records("surplus_decisions") if v["panel"] == panel}
    time = np.stack([data["seconds"], data["single"][:, :, 1], data["single"][:, :, 2]], axis=2)
    result = {}
    with np.load(HOME / f"{panel}-calls.npz") as f:
        if set(info) != set(f.files):
            raise ValueError("Missing or repeated histories")
        for key, row in info.items():
            choice = f[key]
            if fingerprint(choice) != row["digest"] or (choice >= 0).sum() != int(row["calls"]):
                raise ValueError("Observed decisions changed")
            order = paths(panel) if choice.shape[-1] == 3 else sequence(panel)
            result[key] = summary(choice, y[:, order], time[:, order])
    for key in ("single", "pair", "difference"):
        n = 3 if panel == "found" else 4
        plan = f"fixed_{n}_{2**n - 1}_{key}"
        (original,) = [
            r
            for r in records("jury_scores")
            if r["family"] == panel and r["method"] == key and int(r["prefix"]) == n
        ]
        for metric in ("seconds", "f1", "falls"):
            np.testing.assert_allclose(
                float(original[metric]), result[plan][metric].mean(), atol=2.0e-10, rtol=0.0
            )
    return result, info


def threshold(panel, data, y):
    raw = observed(panel, data)
    x = paths(panel)
    _, forecasts, _ = policy(panel, data)
    score = np.where(data["empty"], 0, np.clip(raw["single"], 0, 1))
    v = score[:, x].reshape(-1, 3)
    z = gains(v, y[:, x].reshape(-1, 3))[:, 2]
    c = data["seconds"][:, x].reshape(-1, 3)[:, 2]
    loss = area(z[:, None], c[:, None], forecasts)
    averaged = loss.reshape(len(y), -1, len(RULES)).mean(1)
    summary_rows = []
    for j, key in enumerate(RULES):
        p = forecasts[:, j]
        delta = z - c * PRIMARY[panel]
        actual = delta * (p > PRIMARY[panel])
        summary_rows.append(
            dict(
                panel=panel,
                rule=key,
                loss=averaged[:, j].mean(),
                take=(p > PRIMARY[panel]).mean(),
                seconds=np.mean(c * (p > PRIMARY[panel])),
                utility=actual.mean(),
                perfect=np.maximum(delta, 0).mean(),
                gain=z.mean(),
            )
        )
    return dict(zip(RULES, averaged.T, strict=True)), summary_rows


def tests(panel, v, loss, group, names):
    p = PRIMARY[panel]
    j = PRICES.index(p)
    first = v[f"option_{j}"]
    benefit = first["f1"] - p * first["seconds"]
    avg = normalizer(group)
    rows = []
    for rule in ("ordinary", "separate"):
        x = avg(loss[rule] - loss["weighted"])
        rows.append(dict(panel=panel, measure="area_saved", control=rule, **limits(x)))
    for rule in ("commit", "threshold"):
        alt = v[f"{rule}_{j}"]
        x = avg(benefit - (alt["f1"] - p * alt["seconds"]))
        rows.append(dict(panel=panel, measure="net_gain", control=rule, **limits(x)))
    times = avg(np.stack([v[k]["seconds"] for k in names], axis=1))
    grade = avg(np.stack([v[k]["f1"] for k in names], axis=1))
    target = avg(first["seconds"])
    ref = frontier(times, grade, target)[0]
    x = avg(first["f1"]) - ref
    rows.append(dict(panel=panel, measure="f1_gain", control="mixture", **limits(x)))
    return rows


def results(panel):
    data = data_for(panel)
    books = data["ids"] // 100000
    y = truth(panel, data["ids"])
    v, info = displays(panel, data, y)
    loss, final = threshold(panel, data, y)
    common = [f"fixed_3_{mask}_single" for mask in range(1, 8)]
    all_fixed = [k for k in info if k.startswith("fixed_")]
    tests_run = tests(panel, v, loss, books, common)
    a = v["fixed_3_7_single"]
    grade = a["f1"].mean()
    seconds = a["seconds"].mean()
    price = minimum(v, common, grade - 0.01)
    broad = minimum(v, all_fixed, grade - 0.01)
    fees = [
        dict(panel=panel, menu=name, goal=grade - 0.01, reference_s=seconds, **cost)
        for name, cost in [("seven", price), ("all", broad)]
    ]
    totals, works, mixtures = [], [], []
    for key, vals in v.items():
        rec = info[key]
        first = {k: float(row.mean()) for k, row in vals.items()}
        p = float(rec["price"])
        row = dict(
            panel=panel,
            key=key,
            method=rec["method"],
            views=rec["views"],
            price=p,
            n=len(y),
            **first,
            full_gain=first["f1"] - grade,
            ratio=seconds / first["seconds"],
            ratio_fixed=price["seconds"] / first["seconds"],
            ratio_broad=broad["seconds"] / first["seconds"],
        )
        totals.append(row)
        if p >= 0:
            for menu, names in [("seven", common), ("all", all_fixed)]:
                ref = tied(v, names, row["seconds"])
                mixtures.append(
                    dict(
                        panel=panel,
                        key=key,
                        menu=menu,
                        seconds=first["seconds"],
                        f1=first["f1"],
                        delta=first["f1"] - ref["bound"],
                        **ref,
                    )
                )
        for work in np.unique(books):
            m = books == work
            works.append(
                dict(
                    panel=panel,
                    key=key,
                    book=work,
                    n=int(m.sum()),
                    **{k: float(z[m].mean()) for k, z in vals.items()},
                )
            )
    return dict(
        scores=totals, works=works, mixtures=mixtures, minimum=fees, effects=tests_run, final=final
    )


def main():
    for stamp in ("SURPLUS-APPLIED", "SURPLUS-GRADE-CODE", "JURY-RESULTS"):
        verify(stamp + ".sha256")
    tables = [results(panel) for panel in PANELS]
    for name in tables[0]:
        rows = [r for table in tables for r in table[name]]
        if name == "effects" and len(rows) != 10:
            raise ArithmeticError("Incorrect comparison family")
        write("surplus_" + name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()

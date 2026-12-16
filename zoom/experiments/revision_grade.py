"""Evaluate the frozen routes without changing a price or a selection."""

import numpy as np

from src.data import RESULTS
from src.enumeration_addresses import Surface, load
from src.referral import BUDGETS, PRIMARY, allocation
from src.referral_grade import blend, paired, probabilities
from src.revision_area import CONTROLS
from src.revision_grade import benefit_stats, benefit_table, calibration, records, summary
from src.vertex_study import verify

from .common import write
from .referral_fit import inventory
from .referral_grade import truth
from .revision_fit import examples
from .revision_freeze import check, required, retrieve


def read():
    required()
    verify("REVISION-GRADE.sha256")
    data = examples("valid")
    index = inventory(data)
    surfaces = [Surface.from_request(r.x) for r in data]
    raw, old, meta = retrieve("local", index, surfaces)
    check(meta, index, data)
    pooled, new, _ = retrieve("full", index, surfaces)
    prior = load(RESULTS / "enumeration_replies.npz", index, len(data))["ends_any"]
    for s, a, b in zip(surfaces, raw, prior, strict=True):
        if s.names(a.spans(0.55)) != s.names(b):
            raise ArithmeticError("Raw replay failed")
    gold, groups, views = truth(data)
    return (
        data,
        surfaces,
        dict(raw=raw, local=old, average=pooled, full=new),
        meta,
        gold,
        groups,
        views,
    )


def main():
    data, surfaces, menus, meta, gold, groups, views = read()
    n = len(data)
    k = allocation(n, PRIMARY)
    cost = meta["tokens"]
    predictions = {}
    cal = []
    for name, q in menus.items():
        predictions[name] = records(q, gold, surfaces)
        cal.extend(dict(reader=name, **row) for row in calibration(q, gold))
    write("revision_calibration", cal)
    a, b = predictions["local"], predictions["full"]
    effects = benefit_table(menus["local"], menus["full"], gold, surfaces)
    if not np.allclose(effects[:, 1], b["integrated"][:, 3] - a["integrated"][:, 3]):
        raise ArithmeticError("Different payoffs")
    rows, levels, impact = [], [], []
    contrasts = {}
    for method, scores in predictions.items():
        paid = int(method in ("full", "average"))
        for panel, ids in views.items():
            w = np.full(ids.sum(), float(paid))
            common = dict(method=method, k=n * paid, panel=panel)
            for view, v in scores.items():
                tmp = summary(v[ids], v[ids], w, cost[ids], 2, view)
                if view == "integrated":
                    rows.append(dict(**common, **tmp))
                else:
                    levels.append(dict(**common, view=view, **tmp))
        contrasts[method] = scores["integrated"][:, :3]
    for method, order in {**meta["orders"], "uniform": None}.items():
        for budget in BUDGETS:
            j = allocation(n, budget)
            pay = probabilities(n, order, j)
            if j == k:
                contrasts[method] = blend(a["integrated"][:, :3], b["integrated"][:, :3], pay)
            impact.append(dict(method=method, k=j, **benefit_stats(effects, pay)))
            for panel, ids in views.items():
                if panel != "expanded" and j != k:
                    continue
                common = dict(method=method, k=j, panel=panel)
                for view, v in a.items():
                    tmp = summary(v[ids], b[view][ids], pay[ids], cost[ids], 2, view)
                    if view == "integrated":
                        rows.append(dict(**common, **tmp))
                    else:
                        levels.append(dict(**common, view=view, **tmp))
    write("revision_integral", rows)
    write("revision_displays", levels)
    write("revision_benefit", impact)
    intervals = paired(contrasts["value"], {k: contrasts[k] for k in CONTROLS}, groups, seed=81231)
    write("revision_pairs", intervals)
    print(
        "primary",
        intervals[0]["primary"],
        "min bound",
        min(r["low"] for r in intervals),
        flush=True,
    )
    diagnostics = []
    for method, p in meta["priorities"].items():
        for name, y in zip(("estimated", "actual", "changed"), effects.T[:3], strict=True):
            z = np.maximum(-2, p)
            diagnostics.append(
                dict(
                    method=method,
                    outcome=name,
                    n=n,
                    mean=y.mean(),
                    priority=z.mean(),
                    correlation=np.corrcoef(z, y)[0, 1],
                )
            )
    write("revision_association", diagnostics)
    print("scored", len(rows), len(levels), len(impact), len(intervals), flush=True)


if __name__ == "__main__":
    main()

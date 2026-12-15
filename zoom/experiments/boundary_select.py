"""Lock the nonprefix policies at all six token anchors."""

import json
from time import perf_counter as clock

import pandas as pd

from src.boundary_buy import DUTIES, PLANS, PREFER, execute
from src.boundary_buy import prepare as construct
from src.data import RESULTS

from .common import write
from .edition_budget import prepare, show
from .edition_fit import HOME
from .edition_select import ANCHORS, DECISION, DIM
from .hop_data import titles

SPEC = HOME / "boundaries.json"
NOMINAL = ("prefix", "gain", "price", "outside", "long", "edge", "short", "count", "cheap")


def menus():
    for key in NOMINAL:
        yield key + "_number", dict(names=(key,), duty="all", number=True)
    for k in (*PLANS, "portfolio", "every"):
        names = PREFER if k == "portfolio" else PLANS if k == "every" else (k,)
        tasks = DUTIES if k in ("portfolio", "every") else ("all", "large", "add")
        for duty in tasks:
            yield k + "_" + duty, dict(names=names, duty=duty, number=False)


def grade(p, s, z, d, cfg, a, bill, op):
    unit, reply = bill.unfold(s, z)
    result = show(p, unit, reply, d, bill.width, op)
    assert result["billed"] == bill.charge.sum()
    outside = (bill.shown()[:, 32:]).sum()
    return dict(book=p.j, anchor=a, **result, outside=outside, number=cfg["number"])


def select():
    frozen = json.loads(DECISION.read_bytes())
    pooled = frozen["three"]["pooled"]
    law = frozen["three"]["rules"]["law16"]
    records = []
    times = []
    controls = dict(menus())
    for j in titles("val"):
        p, s, z, d = prepare(j)
        t = clock()
        offers = construct(s, d.law)
        h = clock()
        for name, cfg in controls.items():
            for a in ANCHORS:
                bill = execute(s, offers, anchor=a, **cfg)
                for rule, op in [("pooled", pooled), ("calibrated", law)]:
                    item = grade(p, s, z, d, cfg, a, bill, op)
                    records.append(dict(name=name, rule=rule, **item))
        times.append(dict(book=j, n=len(z), menu=h - t, all=clock() - h))
        print(j, len(records), times[-1], flush=True)
    write("boundary_val_timing", times)
    write("boundary_val_books", records)
    a = (
        pd.DataFrame(records)
        .drop(columns="book")
        .groupby(["name", "rule", "anchor", "number"], as_index=False)
        .mean()
    )
    a["reads"] = a.checks / a.requests
    a["tokens"] = a.billed / a.requests
    a["outsiders"] = a.outside / a.requests
    ref = pd.read_csv(RESULTS / "guide_val.csv")
    v = ref[(ref.subset == "primary") & (ref.method == "full")].iloc[0]
    a["margin"] = (a[list(DIM)] - v[list(DIM)].astype(float)).min(axis=1)
    write("boundary_val", a.to_dict("records"))
    x = a.drop(columns="anchor").groupby(["name", "rule", "number"], as_index=False).mean()
    order = x.sort_values(["three", "name", "rule"], ascending=[False, True, True])
    write("boundary_ranking", order.to_dict("records"))
    picked = {}
    for group, mask in {
        "selected": ~order.number,
        "portfolio": order.name.str.startswith(("portfolio", "every"))
        & ~order.name.str.endswith("_add"),
        "additive": order.name.str.endswith("_add"),
        "popular": order.name == "prefix_all",
        "number": order.number,
        "calibrated": (~order.number) & (order.rule == "calibrated"),
        "pooled": (~order.number) & (order.rule == "pooled"),
    }.items():
        row = order[mask].iloc[0]
        picked[group] = dict(name=row["name"], rule=row.rule, **controls[row["name"]])
    for key, cap in (("fastest", 16), ("largest", 32)):
        c = (
            a[(~a.number) & (a.anchor <= cap)]
            .sort_values(
                ["margin", "three", "anchor", "name", "rule"],
                ascending=[False, False, True, True, True],
            )
            .iloc[0]
        )
        picked[key] = dict(name=c["name"], rule=c.rule, anchor=int(c.anchor), **controls[c["name"]])
    SPEC.write_text(json.dumps(picked, indent=2, sort_keys=True) + "\n")
    print(picked, flush=True)
    z = a[(a.name == picked["selected"]["name"]) & (a.rule == picked["selected"]["rule"])]
    print(
        z[["name", "rule", "anchor", *DIM, "three", "margin", "reads", "outsiders", "tokens"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    select()

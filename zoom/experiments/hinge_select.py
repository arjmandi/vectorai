"""Freeze purchases, risk cutoffs and rendering using only development evidence."""

import json

import numpy as np
import pandas as pd

from src.clause_data import ROOT, read
from src.clean_rule import choose_threshold
from src.hinge_plan import DISPLAYS, GRID, NEW, Plan, decide, prices, render
from src.marker_plan import ALTERNATIVES, UNITS, panels
from src.opinion_buy import order
from src.opinion_scores import columns

from .common import write
from .marker_fit import DEV, stored
from .marker_inputs import cache

OUT = ROOT / "output" / "hinge.json"


def best(df, extra=()):
    if len(df) == 0:
        raise ValueError("No matching rules")
    order = [*extra, "complete", "f1", "paid", "rule", "render"]
    return df.sort_values(
        order, ascending=[k in ("paid", "rule", "render") for k in order], kind="stable"
    ).iloc[0]


def choose(frame):
    df = frame[frame.post == "continuous"].copy()
    base = df[df.rule == "all"].set_index("render")
    direct = best(df[df.rule.isin(ALTERNATIVES) & (df.render == "log")])
    earlier = best(df[df.rule.isin(UNITS)])
    new = df[df.rule.isin(NEW)].copy()
    new["difff"] = new.f1 - new.render.map(base.f1)
    new["diffc"] = new.complete - new.render.map(base.complete)
    new["worst"] = np.minimum(new.difff, new.diffc)
    ok = new.difff >= -0.01
    selected = best(new[ok]) if ok.any() else best(new, ("worst",))
    spec = dict(
        direct=direct.rule,
        earlier=dict(rule=earlier.rule, render=earlier.render),
        selected=dict(rule=selected.rule, render=selected.render, qualified=bool(ok.any())),
    )
    spec["threshold"] = {}
    for post in ("continuous", "binned"):
        group = frame[(frame.post == post) & (frame.render == "log")]
        assert len(group) == len(GRID) + 2
        spec["threshold"][post] = dict(zip(group.rule, group.threshold, strict=True))
    return spec


def select():
    book = read("dev")
    prep = stored(cache("dev"))
    f = stored(DEV)
    groups = panels(book, prep, order(book.text))
    bids = prices(book, f, GRID)
    schedule = decide(groups, prep, f, 16, GRID, bids)
    for k in ("none", "all"):
        schedule[k] = Plan.empty(prep, k == "all")
    ans = book.marks()
    record = []
    needed = ans.tag != 0
    for rule, item in schedule.items():
        for post in ("continuous", "binned"):
            after = f["continuous" if post == "continuous" else "plain_binned"]
            p = np.where(item.shown, after, f["plain"]).reshape(ans.marked.shape)
            cut, f1 = choose_threshold(ans.marked, p)
            for view in DISPLAYS:
                shown = render(book, p, view)
                v = columns(book, ans, shown)
                hit = v["complete"][needed].mean(0)
                record.append(
                    dict(
                        rule=rule,
                        render=view,
                        post=post,
                        paid=item.paid.sum(),
                        released=item.shown.sum(),
                        threshold=cut,
                        f1=f1,
                        complete=hit.mean(),
                        c48=hit[0],
                        c112=hit[1],
                        c224=hit[2],
                    )
                )
    spec = choose(pd.DataFrame(record))
    print("choice", {k: v for k, v in spec.items() if k != "threshold"}, flush=True)
    data = json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists() and OUT.read_text() != data:
        raise ArithmeticError("Development choice drift")
    OUT.write_text(data)
    write("hinge_selection", record)


if __name__ == "__main__":
    select()

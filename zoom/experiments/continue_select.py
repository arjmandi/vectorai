"""Freeze the least expensive development policies, separately by architecture."""

import json
import sys

import pandas as pd
import torch

from src.data import OUT

from .common import write
from .continue_fit import DEV, ORDERS, SPLITS
from .continue_menu import run, trees

PICK = OUT / "continuation.json"


def fit_trees():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for split in SPLITS:
        for order in ORDERS:
            trees(split, order)
            print(split, order, flush=True)


def choose():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = []
    for task in DEV:
        data.extend(run(task))
    write("continuation_folds", data)
    x = pd.DataFrame(data)
    assert x.groupby(["goal", "method"]).task.nunique().eq(3).all()
    y = x.groupby(["goal", "order", "family", "method", "eligible"], as_index=False)[
        ["calls", "tokens", "rate", "failure", "unseen"]
    ].mean()
    write("continuation_validation", y.to_dict("records"))
    mapping = {}
    for goal, g in y[y.eligible].groupby("goal"):
        pick = {}
        for prefix, part in (("all", g), *((a, g[g.order == a]) for a in ORDERS)):
            z = part.sort_values(["calls", "tokens", "method"], kind="stable")
            vals = {name: rows.method.iloc[0] for name, rows in z.groupby("family")}
            vals["winner"] = z.method.iloc[0]
            vals["curve"] = z[z.method.str.endswith("_curve")].method.iloc[0]
            pick[prefix] = vals
            print(goal, prefix, vals, round(z.calls.iloc[0], 6), flush=True)
        mapping[goal] = pick
    PICK.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")


def chosen():
    return json.loads(PICK.read_text())


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        fit_trees()
    elif sys.argv[1:] == ["select"]:
        choose()
    else:
        raise ValueError("fit or select")

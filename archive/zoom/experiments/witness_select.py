"""Select by expected question-audit cost on entire held-out development collections."""

import json
import sys

import pandas as pd

from src.data import OUT

from .common import write
from .witness_data import DEV, read
from .witness_orders import evaluate, menu

CHOICE = OUT / "witness.json"


def choose():
    rows = []
    for task in DEV:
        c = read(task)
        for goal, options in menu(c):
            rows.extend(evaluate(c, options, goal, False))
            print(task, goal, len(rows), flush=True)
    write("witness_validation_detail", rows)
    frame = pd.DataFrame(rows)
    assert frame.groupby(["goal", "method"]).task.nunique().eq(3).all()
    scores = frame.groupby(["goal", "method", "kind", "feedback"], as_index=False)[
        ["calls", "tokens", "rate", "failure"]
    ].mean()
    write("witness_validation", scores.to_dict("records"))
    mapping = {}
    for goal, g in scores.groupby("goal"):
        ordered = g.sort_values(["calls", "tokens", "method"], kind="stable")

        def take(t):
            return t.method.iloc[0]

        best = take(ordered[ordered.kind != "equal"])
        same = "equal_" + best
        assert same in set(g.method)
        mapping[goal] = dict(
            main=best,
            equal=take(ordered[ordered.kind == "equal"]),
            matched=same,
            simple=take(ordered[ordered.kind == "simple"]),
            trained=take(ordered[ordered.kind == "trained"]),
            feedback=take(ordered[ordered.kind == "feedback"]),
            single=take(ordered[(~ordered.feedback) & (ordered.kind != "equal")]),
        )
        print(goal, mapping[goal], flush=True)
    CHOICE.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")


def chosen():
    return json.loads(CHOICE.read_text())


if __name__ == "__main__":
    if sys.argv[1:] != ["select"]:
        raise ValueError("use select")
    choose()

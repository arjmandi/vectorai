"""Paired source-level bit deltas for the forecast experiment."""

import json

import numpy as np
from qa_report import draws, gain
from sign_refresh import PROGRAMS
from sign_stream import SLOPE
from surface_fit import ROOT

from common import save_csv

SEED = 645531
FAMILY = 6


def aggregate(rows):
    costs, fits = {}, {}
    order = None
    for program in dict.fromkeys(x["method"] for x in rows):
        r = [x for x in rows if x["method"] == program]
        key = [(x["i"], x["version"], x["available"]) for x in r]
        if len(set(key)) != 20 or len(r) != 20 or (order is not None and key != order):
            raise ValueError("Invalid pairing")
        order = key
        w = draws([x["i"] for x in r], SEED)
        costs[program] = w @ np.array([x["bits"] for x in r]) / w.sum(1)
        fits[program] = (
            100 * (w @ np.array([x["bits"] <= x["available"] for x in r], float)) / w.sum(1)
        )
    return order, costs, fits


def main():
    rows = json.loads((ROOT / "sign-forecast.json").read_text())["rows"]
    old = json.loads((ROOT / "sign-law.json").read_text())["rows"]
    prev = [
        dict(method="old_" + r["guide"], **r)
        for r in old
        if r["slope"] == SLOPE and r["free"] == -1
    ]
    keys, costs, fits = aggregate(rows + prev)
    if len(keys) != 20:
        raise ValueError("Missing version")
    paired = []
    for name, rivals in [
        ("filter", [g for g in PROGRAMS if g != "field"]),
        ("prefix", [g for g in costs if g.startswith("old_") and g != "old_field"]),
        ("prior_field", ["old_field"]),
    ]:
        for metric, obs, sign in [("bits", costs, -1), ("fits", fits, 1)]:
            paired.append(
                dict(menu=name, metric=metric, **gain(obs, "field", rivals, sign, FAMILY))
            )
    save_csv(ROOT / "sign-forecast-comparisons.csv", paired)


if __name__ == "__main__":
    main()

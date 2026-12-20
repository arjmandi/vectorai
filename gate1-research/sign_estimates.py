"""Paired price diagnostics on the measured sign strings. This is not a storage claim."""

import json

import numpy as np
from qa_report import draws, gain
from sign_law import FREE, GUIDES, SLOPES
from surface_fit import ROOT

from common import save_csv

SEED = 214714
FAMILY = 2 * len(SLOPES) * len(FREE)


def main():
    rows = json.loads((ROOT / "sign-law.json").read_text())["rows"]
    metrics = []
    for f in FREE:
        for slope in SLOPES:
            costs = {}
            fits = {}
            order = None
            for guide in GUIDES:
                r = [x for x in rows if (x["free"], x["slope"], x["guide"]) == (f, slope, guide)]
                keys = [(x["i"], x["version"]) for x in r]
                if len(set(keys)) != 20 or len(r) != 20 or (order is not None and keys != order):
                    raise ValueError("Wrong pairing")
                order = keys
                w = draws([x["i"] for x in r], SEED)
                costs[guide] = (w @ np.asarray([x["bits"] for x in r])) / w.sum(1)
                fits[guide] = (
                    100
                    * (w @ np.asarray([x["bits"] <= x["available"] for x in r], float))
                    / w.sum(1)
                )
            for k, values, sign in (("cost", costs, -1), ("within_estimate", fits, 1)):
                metrics.append(
                    dict(
                        free=f,
                        slope=slope,
                        metric=k,
                        **gain(values, "field", [g for g in GUIDES if g != "field"], sign, FAMILY),
                    )
                )
    save_csv(ROOT / "sign-estimates.csv", metrics)


if __name__ == "__main__":
    main()

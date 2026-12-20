"""Paired development analysis on full states only. This is a reference and cannot compete."""

import json

import numpy as np
from qa_report import draws, gain
from state_report import ENDPOINTS, SEED
from surface_fit import ROOT

from common import save_json


def review(initial, revised):
    if len(initial) != 20 or len(revised) != 20:
        raise ValueError("Incomplete panel")
    for x, y in zip(initial, revised, strict=True):
        if any(x[k] != y[k] for k in ("i", "version", "uid", "target")):
            raise ValueError("Wrong pairing")
    w = draws([x["i"] for x in initial], SEED)
    by = dict(
        old=[x["teacher"] for x in initial],
        new=[x["revised"] for x in revised],
        raw=[x["wording"] for x in initial],
    )
    if not (w.sum(1) == 20).all():
        raise ValueError("Unexpected group size")
    tests = []
    for metric in ENDPOINTS:
        denom = 6400 if metric == "correct" else 40
        scores = {
            k: (100 / denom) * (w @ np.array([a[metric] for a in v], float)) for k, v in by.items()
        }
        tests.append(
            dict(
                metric=metric,
                raw=scores["raw"][0],
                **gain(scores, "new", ["old"], 1, len(ENDPOINTS)),
            )
        )
    changed = sum(x["projection"]["changed"] for x in revised)
    agree = sum(x["wording"] == y["revised"] for x, y in zip(initial, revised, strict=True))
    return dict(draws=10000, seed=SEED, tests=tests, changed=changed, agreement=agree)


if __name__ == "__main__":
    result = review(
        json.loads((ROOT / "contrast-teacher.json").read_text())["rows"],
        json.loads((ROOT / "state-teacher.json").read_text())["rows"],
    )
    save_json(ROOT / "state-reference.json", result)
    print("verified", result["agreement"], result["changed"])

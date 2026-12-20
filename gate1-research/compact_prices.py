"""Paired exact-grid prices for a prescribed full observation stream."""

import json

import numpy as np
from qa_report import draws, gain
from refresh_fit import DIRECT, PROGRAMS
from scope_sources import VERSIONS
from surface_fit import ROOT

from common import save_csv

SEED = 612440
MEASURES = ("bits", "cap", "worst", "within_448", "within_416")


def main():
    rows = json.loads((ROOT / "compact-price.json").read_text())["rows"]
    keys = [(i, v) for i in range(5) for v in VERSIONS]
    readings = {}
    for g in PROGRAMS:
        values = [x for x in rows if x["method"] == g]
        if [(r["i"], r["version"]) for r in values] != keys:
            raise ValueError("Invalid pairing")
        readings[g] = values
    readings["lowest"] = [
        min((readings[g][i] for g in DIRECT), key=lambda x: (x["cap"], x["exact_bits"]))
        for i in range(len(keys))
    ]
    w = draws([x[0] for x in keys], SEED)
    scores = {m: {} for m in MEASURES}
    table = []
    for g, rs in readings.items():
        caps = np.asarray([r["cap"] for r in rs])
        cost = np.asarray([r["exact_bits"] for r in rs])
        scores["cap"][g] = (w @ caps) / w.sum(1)
        scores["bits"][g] = (w @ cost) / w.sum(1)
        scores["worst"][g] = (np.where(w > 0, caps[None, :], 0)).max(1)
        for b in (448, 416):
            scores[f"within_{b}"][g] = 100 * (w @ (caps <= b).astype(float)) / w.sum(1)
        table.append(
            dict(
                method=g,
                records=len(rs),
                **{m: float(scores[m][g][0]) for m in MEASURES},
                min_cap=int(caps.min()),
                total=int(caps.sum()),
                transported_at_448=int((caps <= 448).sum()),
                with_old_header=int((caps <= 428).sum()),
                transported_at_416=int((caps <= 416).sum()),
            )
        )
    tests = []
    for menu, rivals in [("fixed", DIRECT), ("selection", (*DIRECT, "lowest"))]:
        for m in MEASURES:
            orient = 1 if m.startswith("within") else -1
            tests.append(
                dict(
                    menu=menu,
                    metric=m,
                    **gain(scores[m], "field", rivals, orient, 2 * len(MEASURES)),
                )
            )
    save_csv(ROOT / "compact-prices.csv", table)
    save_csv(ROOT / "compact-price-comparisons.csv", tests)


if __name__ == "__main__":
    main()

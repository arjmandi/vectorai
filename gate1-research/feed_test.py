"""Evaluate prescribed log-prior architectures on the complete, previously seen sign paths."""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from feed_prior import NEW, REFERENCE, predict
from front_read import SHEET
from prior_lag import PROBES, Filter, measure
from prior_report import DIRECT
from qa_report import gain
from sign_forecast import evidence
from sign_law import FULL
from sign_price import CAP, strip
from sign_refresh_report import aggregate
from string_screen import small, source
from surface_fit import ROOT

from common import digest, save_csv, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    items = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == FULL]
    base = ROOT / "prior-lag.json"
    old = json.loads(base.read_text())["rows"]
    ref = {(x["i"], x["version"], x["method"]): x for x in old}
    assert len(items) == 20 and len(ref) == len(PROBES) * 20
    if args.pilot:
        items = items[:1]
    rows = []
    for j, x in enumerate(items, 1):
        orig = source(x)
        initial = strip(orig, -1)
        full = strip(orig, 0)
        parts = evidence(full, p)
        budget = 8 * (CAP - len(initial))
        with torch.inference_mode():
            m = Filter(read(initial, p), p, public)
            for name in NEW:
                rec = measure(m, name, parts, update=predict)
                if name in REFERENCE:
                    y = ref[x["i"], x["version"], name]
                    assert (
                        y["bits"] == rec["bits"]
                        and y["stages"] == rec["stages"]
                        and y["calls"] == rec["calls"]
                    )
                rows.append(
                    dict(i=x["i"], version=x["version"], method=name, available=budget, **rec)
                )
        print(j, len(items), round(clock() - start, 1), flush=True)
    label = "feed-pilot.json" if args.pilot else "feed-ideal.json"
    save_json(
        ROOT / label,
        dict(
            rows=rows,
            source=digest(SHEET),
            reference=digest(base),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=clock() - start,
        ),
    )
    if args.pilot:
        return
    allrows = rows + [x for x in old if x["method"] not in NEW]
    _, scores, _ = aggregate(allrows)
    summary = []
    for method in scores:
        r = [x for x in allrows if x["method"] == method]
        summary.append(
            dict(
                method=method,
                records=len(r),
                fits=sum(x["bits"] <= x["available"] for x in r),
                bits=scores[method][0],
                unique=np.mean([x["unique"] for x in r]),
                first=np.mean([x["first"] for x in r]),
                calls=sum(x["calls"] for x in r),
                seconds=sum(x["elapsed_s"] for x in r),
            )
        )
    save_csv(ROOT / "feed-ideal-summary.csv", summary)
    field = "restart_force"
    menu = list(dict.fromkeys(DIRECT + tuple(x for x in NEW if x != field)))
    contests = [("all", menu)] + [(s, [s]) for s in NEW if s != field]
    save_csv(
        ROOT / "feed-ideal-comparisons.csv",
        [
            dict(menu=key, **gain(scores, field, other, -1, len(contests)))
            for key, other in contests
        ],
    )


if __name__ == "__main__":
    main()

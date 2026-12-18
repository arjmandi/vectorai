"""Separate changes due to thinning the observation grid from display and answer judgments."""

import csv
import sys

import numpy as np

from src.petal import check
from src.tulip import COUNTS, ROOT
from src.tulip_read import inventory, read, reopen
from src.tulip_signal import curves, loss
from src.velocity_store import check_seals


def measure(split):
    check_seals(
        "TULIP-SIGNAL-PLAN",
        "TULIP-SIGNAL-CODE",
        "TULIP-MEASURE-CODE",
        "TULIP-READ-CODE",
        "TULIP-READ-" + split.upper(),
        "TULIP-INPUTS-" + split.upper(),
    )
    out = []
    for src, t in zip(inventory(split), read("read_" + split), strict=True):
        check(float(t["max_all"]) == int(t["changed"]) == 0 and int(t["checks"]) > 0)
        items, edges, y = reopen(src, t)
        full = curves(items, edges, y, 2)
        for level in (0, 1):
            partial = curves(items, edges, y, level)
            for tag in ("last", "mean4"):
                r = [loss(a, b, tag) for a, b in zip(partial, full, strict=True)]
                check(len(r) == 240)
                totals = {k: (max if k == "peak" else sum)(row[k] for row in r) for k in r[0]}
                altered = sum(any(z["altered"] for z in r[q : q + 8]) for q in range(0, len(r), 8))
                forecasts = sum(
                    any(z["missing"] for z in r[q : q + 8]) for q in range(0, len(r), 8)
                )
                schedule = items[:, -1] <= level
                check(
                    totals["probes"]
                    == int(schedule.sum())
                    == int(src["endpoints" if not level else "step16"])
                )
                check(
                    totals["dense"] == int(t["prompts"])
                    and totals["missing"] == int((~schedule).sum())
                )
                out.append(
                    dict(
                        split=split,
                        book=t["book"],
                        start=level,
                        signal=tag,
                        cores=len(r),
                        questions=30,
                        can_change=forecasts,
                        changed=altered,
                        **totals,
                    )
                )
        print(
            split,
            t["book"],
            totals["dense"],
            totals["missing"],
            round(totals["concealed"], 3),
            flush=True,
        )
    return out


def main(split, mode):
    check(split in COUNTS and mode in ("export", "verify"))
    table = measure(split)
    key = "signal_" + split
    if mode == "export":
        with (ROOT / "results" / ("tulip_" + key + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0])
            w.writeheader()
            w.writerows(table)
    for a, b in zip(read(key), table, strict=True):
        check(a.keys() == b.keys())
        for k, r in b.items():
            check(
                a[k] == str(r)
                or (isinstance(r, float) and np.isclose(float(a[k]), r, rtol=1e-10, atol=1e-10))
            )
    print("verified", split, mode, len(table))


if __name__ == "__main__":
    main(*sys.argv[1:])

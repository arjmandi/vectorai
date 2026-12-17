"""Independent recount of the samples, maxima, order changes and model costs."""

import sys
from statistics import median

import numpy as np

from src.data import RESULTS
from src.guten_terms import STRIDES
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog, require
from .guten_field import ROUNDS
from .reader_replay import compare, records

LABEL = "guten_sampling"
KEYS = ("samples", "asked", "parts", "different", "moved", "top", "alt_value", "alt_moved")


def recount(books, spend, runs):
    meta = {r["book"]: r for r in books}
    cost = {r["book"]: r for r in spend}
    a = {(r["book"], int(r["stride"]), int(r["rep"])): r for r in runs}
    require(len(meta) == len(books) == len(spend) == len(cost) > 0)
    require(len(a) == len(runs) == len(meta) * len(STRIDES) * ROUNDS)
    totals = {h: np.zeros(ROUNDS) for h in STRIDES}
    raw = {h: dict.fromkeys(KEYS, 0) for h in STRIDES}
    worst = dict.fromkeys(STRIDES, 0.0)
    win = dict.fromkeys(STRIDES, 0)
    build = prep = 0.0
    for i, m in meta.items():
        z = cost[i]
        require(
            z["input"] == m["input"]
            and z["split"] == m["split"]
            and int(m["words"]) == int(z["words"])
        )
        build += float(z["layout"]) + float(z["dictionary"])
        prep += float(z["prepare"])
        n = int(m["questions"])
        parts = int(z["parts"]) * n
        dense = n * int(z["words"])
        times = {}
        require(n == int(z["asked"]) and 0 <= int(z["empty"]) <= n)
        for h in STRIDES:
            group = [a[i, h, r] for r in range(ROUNDS)]
            one = group[0]
            vals = {k: int(one[k]) for k in KEYS}
            require(all(v >= 0 for v in vals.values()))
            require(
                all(
                    t["split"] == z["split"] and all(t[k] == one[k] for k in (*KEYS, "loss"))
                    for t in group
                )
            )
            require(
                vals["asked"] == n and vals["parts"] == parts and parts <= vals["samples"] <= dense
            )
            require(vals["top"] <= n and all(vals[k] <= parts for k in KEYS[3:]))
            if h in (0, 1):
                require(sum(vals[k] for k in KEYS[3:]) == 0 and float(one["loss"]) == 0.0)
                require(
                    vals["samples"] == dense
                    if h == 1
                    else vals["samples"] <= 2 * parts + int(z["hits"])
                )
            for k, v in vals.items():
                raw[h][k] += v
            worst[h] = max(worst[h], float(one["loss"]))
            elapsed = np.array([float(t["seconds"]) for t in group])
            require(np.isfinite(elapsed).all() and (elapsed > 0).all())
            totals[h] += elapsed
            times[h] = median(elapsed)
        for h in STRIDES:
            win[h] += int(times[h] < times[1])
    rows = []
    ref = median(totals[1])
    for h in STRIDES:
        wall = totals[h]
        seconds = median(wall)
        rows.append(
            dict(
                stride=h,
                **raw[h],
                worst=worst[h],
                fraction=raw[h]["samples"] / raw[1]["samples"],
                seconds=seconds,
                low=wall.min(),
                high=wall.max(),
                ratio=ref / seconds,
                faster=win[h],
                build=build,
                prepare=prep,
                query=prep + seconds,
                with_build=build + prep + seconds,
                stage_ratio=(prep + ref) / (prep + seconds),
                full_ratio=(build + prep + ref) / (build + prep + seconds),
            )
        )
    return rows


def main(export=False):
    check_seals("GUTEN-DATA", "GUTEN-PEAKS")
    results = recount(catalog(), catalog(name="guten_field"), records("guten_clock"))
    if export:
        require(not (RESULTS / (LABEL + ".csv")).exists())
        write(LABEL, results)
    print("verified", compare(records(LABEL), results))
    print(next(r for r in results if r["stride"] == 0))


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["export"]))
    main(len(sys.argv) > 1)

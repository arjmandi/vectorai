"""Verify unresolved set certificates without asking the models for any new predictions."""

import json
import sys
import time

import numpy as np
import pandas as pd

from .common import write
from .hop_data import chapter, titles
from .hop_eval import Evidence
from .hop_fit import gather
from .package_budget import solve_policy
from .package_order import CHOICE, anchors, labels_with_ids


def run(split):
    cfg = json.loads(CHOICE.read_bytes())["selected"]
    jobs = {
        "step": (8, 10, 12, 14, 16, 18),
        "wide": (8, 12, 16, 20, 21),
        "twice": (10, 14),
        "cheap": (8, 12),
        "fixed": (14,),
    }
    logs = []
    start = time.perf_counter()
    for j in titles(split):
        x, u, edges = anchors(j)
        pair = edges[cfg["pair"]]
        truth = Evidence(chapter(j), labels_with_ids(j))
        best = None
        records = []
        for method, schedule in jobs.items():
            seq, z, gap, received = solve_policy(u, pair, cfg, schedule=schedule, counts=True)
            reward = truth.evaluate(gather(x, seq))
            records.append(
                dict(
                    book=j,
                    n=len(x),
                    method=method,
                    seconds=z["seconds"],
                    solve=z["solve"],
                    states=z["states"],
                    width=z["width"],
                    counted=z["counts"],
                    failed=int((gap > 0.01 - 1.0e-11).sum()),
                    gap=gap.mean(),
                    worst=gap.max(),
                    reward=received.mean(),
                    all8=reward[8]["complete"].mean(),
                    cap=received + gap,
                )
            )
            best = received if best is None else np.maximum(best, received)
        for rec in records:
            assert np.all(rec.pop("cap") >= best - 1.0e-9)
            logs.append(rec)
        print(
            split,
            j,
            round(time.perf_counter() - start, 1),
            [v["failed"] for v in records],
            flush=True,
        )
    tag = f"hop_count_{split}"
    write(tag + "_logs", logs)
    table = []
    for val, g in pd.DataFrame(logs).groupby("method"):
        row = dict(
            method=val,
            n=g.n.sum(),
            seconds=g.seconds.sum(),
            solve=g.solve.sum(),
            counted=g.counted.sum(),
            failed=g.failed.sum(),
            worst=g.worst.max(),
            all8=g.all8.mean(),
        )
        for key in ("states", "width", "gap", "reward"):
            row[key] = np.average(g[key], weights=g.n)
        table.append(row)
        print(row, flush=True)
    write(tag, table)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)

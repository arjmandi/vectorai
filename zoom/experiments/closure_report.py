"""Summarize legal paths and compute within-document differences."""

import sys

import numpy as np
import pandas as pd

from .closure_grade import ALL, output
from .closure_read import MODES
from .common import write
from .route_report import contrasts, draws, panels, read

QUALITY = (
    "area",
    "crop",
    "words",
    "first",
    "late",
    "empty",
    "wait",
    "cut",
    "unsafe",
    "once",
    "lost",
    "exact",
)
PAIR = (
    ("paths", "whole"),
    ("paths", "direct"),
    ("paths", "endpoint"),
    ("paths", "word"),
    ("paths", "prefix"),
    ("paths", "repair_paths"),
    ("paths", "unprotected"),
    ("paths", "oracle"),
    ("direct", "repair_direct"),
    ("word", "repair_word"),
    ("oracle", "unprotected_oracle"),
)


def run(group):
    with np.load(output(group)) as f:
        if f["method"].tolist() != list(ALL) or f["modes"].tolist() != list(MODES):
            raise ValueError("Check policies")
        data = pd.DataFrame({k: f[k] for k in ("id", "level", "part", "count")})
        score = f["score"]
        metrics = f["metrics"].tolist()
    lookup = [metrics.index(v) for v in QUALITY]
    summary = []
    diff = []
    for panel, d in panels(data, group):
        for level, w in d.groupby("level"):
            n = len(w)
            if w.id.nunique() != n:
                raise ArithmeticError("Wrong number of papers")
            b = draws(n)
            for h, mode in enumerate(MODES):
                meta = dict(panel=panel, level=level, mode=mode, n=n)
                s = score[w.index, h]
                values = {}
                for j, m in enumerate(ALL):
                    summary.append(
                        dict(**meta, method=m, **dict(zip(metrics, s[:, j].mean(0), strict=True)))
                    )
                    values[m] = s[:, j][:, lookup]
                for a, c in PAIR:
                    for row in contrasts(values, QUALITY, False, a, b, c):
                        diff.append(dict(**meta, **row))
                        if (
                            row["metric"] == "area"
                            and a == "paths"
                            and c in ("repair_paths", "direct")
                        ):
                            print(
                                panel,
                                level,
                                mode,
                                c,
                                *(round(row[k] * 100, 4) for k in ("delta", "lo", "hi")),
                                flush=True,
                            )
    write("closure_summary_" + group, summary)
    write("closure_diff_" + group, diff)
    cost = read("closure_timing", group)
    resource = []
    for panel, d in panels(cost, group):
        for (level, mode), w in d.groupby(["level", "mode"]):
            resource.append(
                dict(
                    panel=panel,
                    level=level,
                    mode=mode,
                    n=len(w),
                    blocks=w.blocks.mean(),
                    fast=w.fast.sum(),
                    general=w.general.sum(),
                    speed=w.general.sum() / w.fast.sum(),
                    repair=w.repair.sum(),
                    monotone_error=w.extra.max(),
                    corrections=w.corrections.sum(),
                    direct_changed=(w.direct_extra > 1.0e-10).sum(),
                    direct_mean=(w.direct_extra / (w.blocks - 1)).mean(),
                    direct_max=(w.direct_extra / (w.blocks - 1)).max(),
                )
            )
    write("closure_cost_" + group, resource)


if __name__ == "__main__":
    run(sys.argv[1])

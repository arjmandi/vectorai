"""Replay all settings on released numerical responses without a language model."""

import sys

import numpy as np
import pandas as pd

from src.cube_table import intervals, read, resamples
from src.probes_read import evaluate, validate_corners
from src.vertex_study import verify

from .common import write


def report(phase):
    verify("PROBES-READ.sha256")
    verify(f"CUBE-{phase.upper()}-REPLIES.sha256")
    data = read(phase)
    ids, draws = resamples(data.book)
    counts = draws @ np.bincount(ids)
    validate_corners()
    rows = []
    for i, (truth, prices) in enumerate(zip(data.grades, data.price, strict=True)):
        for row in evaluate(truth, prices):
            rows.append(dict(item=data.item[i], book=data.book[i], **row))
        if (i + 1) % 40 == 0:
            print("probes", phase, i + 1, data.n, flush=True)
    name = f"probes_{phase}_"
    write(name + "requests", rows)
    table = pd.DataFrame(rows)
    means = ["mae", "square", "regret", "adverse", "regret1", "regret2", "regret3"]
    counts_of = [
        "exact",
        "outside",
        "changed",
        "harmful",
        "avoidable",
        "changed1",
        "changed2",
        "changed3",
        "harmful1",
        "harmful2",
        "harmful3",
    ]
    keys = ["design", "components", "lost", "width", "bits", "rule"]
    report, bands = [], []
    for key, group in table.groupby(keys, sort=False):
        if not np.all(group.item.to_numpy() == data.item):
            raise ArithmeticError("Unpaired design")
        base = dict(zip(keys, key, strict=True))
        report.append(
            dict(
                **base,
                n=len(group),
                amplification=group.amplification.iloc[0],
                **group[means].mean().to_dict(),
                **group[counts_of].sum().to_dict(),
                largest=group.largest.max(),
                largest_regret=group.largest_regret.max(),
            )
        )
        for field in ("mae", "regret", "changed", "harmful"):
            effect = draws @ np.bincount(ids, weights=group[field]) / counts
            bands.append(dict(**base, metric=field, **intervals(effect)))
    write(name + "summary", report)
    write(name + "intervals", bands)
    view = pd.DataFrame(report)
    print(
        view.loc[
            (view.width == 0) | (view.width == 8),
            ["design", "rule", "width", "largest", "mae", "changed", "harmful", "regret"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    report(sys.argv[1])

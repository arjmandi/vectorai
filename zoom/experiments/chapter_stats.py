"""Separate book and within-book means, then count reversals for individual chapters."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .story_eval import summary


def report(split):
    root = "story_" + split
    x = pd.read_csv(RESULTS / (root + "_matching.csv"))
    focus = ["order", "flow", "combined"]
    summary(x[x.axis == "book"], ["cosine"], focus, root + "_independent")
    data = x[x.axis == "chapter"]
    summary(
        data, ["cosine", "top", "reciprocal", "margin", "chance"], focus, root + "_matching_summary"
    )
    rows = []
    for method, g in data.groupby("method"):
        for metric in ("top", "reciprocal", "margin", "cosine"):
            a = g.pivot(index=["book", "branch"], columns="slot", values=metric)
            for i, j in [(0, 1), (1, 2), (0, 2)]:
                d = a[j] - a[i]
                rows.append(
                    dict(
                        method=method,
                        metric=metric,
                        early=i,
                        late=j,
                        n=len(d),
                        rising=(d > 0).sum(),
                        falling=(d < 0).sum(),
                        flat=(d == 0).sum(),
                        macro=d.groupby("book").mean().mean(),
                        mean=np.mean(d),
                    )
                )
    write(root + "_reversals", rows)
    s = pd.read_csv(RESULTS / (root + "_matching_summary.csv"))
    print(s[s.slot == -1][["method", "books", "requests", "cosine", "top", "reciprocal", "chance"]])


if __name__ == "__main__":
    for panel in sys.argv[1:]:
        report(panel)

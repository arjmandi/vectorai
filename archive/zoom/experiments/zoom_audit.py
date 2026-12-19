"""Paired effects, loss of prior evidence across levels and independent word limits."""

import sys

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS

from .common import bootstrap, write


def main(split="test", file="inc"):
    primary = "joint" if file == "joint" else "increment"
    root = f"{file}_{split}"
    rows = pd.read_csv(RESULTS / (root + "_detail.csv"))
    data = orjson.loads((RESULTS / (root + "_paths.json")).read_bytes())
    comp = []
    for source in ["all", "llm_generated", "rule_validated"]:
        sub = rows if source == "all" else rows[rows.source == source]
        if len(sub) == 0:
            continue
        for metric in ["rl", "r1", "r2"]:
            mat = sub.pivot(index=["id", "level"], columns="method", values=metric)
            for level in ["all", 0, 1, 2]:
                d = mat.groupby(level=0).mean() if level == "all" else mat.xs(level, level="level")
                for k, v in d.items():
                    if k == primary:
                        continue
                    a, lower_ci, u = bootstrap((d[primary] - v).values, np.arange(len(d)), n=2500)
                    comp.append(
                        dict(
                            source=source,
                            metric=metric,
                            level=level,
                            control=k,
                            n=len(d),
                            delta=a,
                            lo=lower_ci,
                            hi=u,
                        )
                    )
    write(root + "_diff", comp)
    keep = []
    for method in dict.fromkeys(r["method"] for r in data):
        cases = [r["path"] for r in data if r["method"] == method]
        for j in [0, 1]:
            lost = [len(set(x[j]) - set(x[j + 1])) for x in cases]
            keep.append(
                dict(
                    method=method,
                    transition=j,
                    n=len(cases),
                    lose_any=int(np.sum(np.array(lost) > 0)),
                    lost=sum(lost),
                    total=sum(len(x[j]) for x in cases),
                )
            )
    write(root + "_kept", keep)
    for r in comp:
        if (
            r["source"] == "all"
            and r["metric"] == "rl"
            and r["level"] == "all"
            and r["control"]
            in ["fit_mmr", "same_initial", "same_separate", "lead", "lexrank", "cap_fit_mmr"]
        ):
            print(r)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Descriptive crossings only; opposite orders on the same machine are not independent."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.density import METHODS

from .common import write

LOOKUP = ("table", "strings", "compact")
FRESH = ("native", "original")
STORED = ("scores", "strings", "table")


def tables(measurements):
    results = []
    for k, sub in measurements.groupby("round"):
        table = sub.pivot(index="run", columns="method", values="elapsed")
        if (
            set(table.columns) != set(METHODS)
            or table.isna().any().any()
            or (table <= 0).any().any()
        ):
            raise ValueError("Incomplete record")
        if sub.served.nunique() != 1 or sub.digest.nunique() != 1:
            raise ArithmeticError("Responses differ")
        mean = table.mean()
        competitors = dict(direct=FRESH, cached=STORED, lookup=LOOKUP)
        for group, names in competitors.items():
            label = min(names, key=mean.get)
            for name in METHODS:
                ratios = table[label] / table[name]
                results.append(
                    dict(
                        round=k,
                        served=int(sub.served.iloc[0]),
                        method=name,
                        control=group,
                        versus=label,
                        s=mean[name],
                        base_s=mean[label],
                        ratio=mean[label] / mean[name],
                        min_ratio=ratios.min(),
                        max_ratio=ratios.max(),
                        min_time=table[name].min(),
                        max_time=table[name].max(),
                    )
                )
    return results


def crossings(all_):
    result = []
    df = pd.DataFrame(all_)
    for (name, kind), sub in df.groupby(["method", "control"]):
        rows = sub.sort_values("round")
        for level in (1.0, 2.0):
            for col in ("ratio", "min_ratio"):
                v = rows[col].to_numpy() > level
                for rule, eligible in (
                    ("first", v),
                    ("sustained", np.logical_and.accumulate(v[::-1])[::-1]),
                ):
                    first = rows.iloc[np.flatnonzero(eligible)[0]] if eligible.any() else None
                    result.append(
                        dict(
                            method=name,
                            control=kind,
                            threshold=level,
                            column=col,
                            condition=rule,
                            round=int(first["round"]) if first is not None else "",
                            calls=int(first.served) if first is not None else "",
                        )
                    )
    return result


def main(job):
    name = f"density_{job}_"
    times = pd.read_csv(RESULTS / (name + "times.csv"))
    results = tables(times)
    write(name + "report", results)
    first = crossings(results)
    write(name + "cross", first)
    for row in results:
        if (
            row["method"] == "compact"
            and row["control"] in ("direct", "cached")
            and row["round"] in (1, 2, 3, 4, 25)
        ):
            print(
                row["round"],
                row["versus"],
                round(row["s"], 4),
                round(row["base_s"], 4),
                round(row["ratio"], 3),
            )


if __name__ == "__main__":
    main(sys.argv[1])

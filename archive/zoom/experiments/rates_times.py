"""Distinguish a computed field, a sparse implementation and a direct solve."""

import sys

import pandas as pd

from src.data import RESULTS
from src.rates_clock import METHODS, RESTRICTED

from .common import write


def verify(traces):
    scores = []
    for (_, level), block in traces.groupby(["fold", "level"]):
        expected = block[block.method == "scan"]
        if set(block.method) != set(METHODS) or expected.digest.nunique() != 1:
            raise ArithmeticError("Missing or unreproducible outputs")
        base = expected.iloc[0]
        for r in block.itertuples():
            if r.price != base.price:
                raise ValueError("Prices do not correspond")
            scores.append(
                dict(
                    method=r.method,
                    level=level,
                    changed=int(r.digest != base.digest),
                    delta_events=r.events - base.events,
                )
            )
    return (
        pd.DataFrame(scores)
        .groupby("method", as_index=False)
        .agg(
            queries=("level", "size"), different=("changed", "sum"), events=("delta_events", "sum")
        )
    )


def summarize(arms):
    sums = arms.groupby(["method", "run", "points"], as_index=False)[
        [
            "queries",
            "tokens",
            "build_s",
            "read_s",
            "elapsed",
            "bytes_kept",
            "bytes_returned",
            "events",
            "diagnostic",
        ]
    ].sum()
    times = sums.groupby(["method", "points"], as_index=False).median(numeric_only=True)
    rows = []
    for level, group in times.groupby("points"):
        base = group.set_index("method")
        for name in METHODS:
            a = base.loc[name]
            candidates = ["direct", "first", "second"]
            if name in RESTRICTED:
                candidates.append("reduced")
            opponent = min(candidates, key=lambda k: base.loc[k, "elapsed"])
            rows.append(
                dict(
                    points=level,
                    method=name,
                    main=opponent,
                    unrestricted=int(name not in RESTRICTED),
                    **{
                        k: a[k]
                        for k in (
                            "queries",
                            "tokens",
                            "bytes_kept",
                            "bytes_returned",
                            "events",
                            "build_s",
                            "read_s",
                            "elapsed",
                            "diagnostic",
                        )
                    },
                    vs_direct=base.loc["direct", "elapsed"] / a.elapsed,
                    vs_best=base.loc[opponent, "elapsed"] / a.elapsed,
                )
            )
    return sums, rows


def main(job):
    root = f"rates_{job}_"
    checks = verify(pd.read_csv(RESULTS / (root + "checks.csv")))
    checks.to_csv(RESULTS / (root + "verification.csv"), index=False)
    totals, report = summarize(pd.read_csv(RESULTS / (root + "clock.csv")))
    totals.to_csv(RESULTS / (root + "totals.csv"), index=False)
    write(root + "profile", report)
    for r in report:
        if r["points"] in (1, 9, 257):
            print(
                r["points"], r["method"], round(r["elapsed"], 5), r["main"], round(r["vs_best"], 3)
            )
    print("different", int(checks.different.sum()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

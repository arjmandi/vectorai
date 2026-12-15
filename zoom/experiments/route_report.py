"""Document-level paired effects. Correct the family of eight designated tests."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .ladder_data import MAIN
from .ladder_views import LEVELS

PRIMARY = ("whole", "singleton", "endpoint", "direct")
QUALITY = (
    "area",
    "crop",
    "words",
    "first",
    "late",
    "worst",
    "regret",
    "cut",
    "unsafe",
    "once",
    "lost",
)
ERROR = ("mae", "bias", "incidence", "rate", "oscillation", "rank_gap")


def read(key, group):
    return pd.read_csv(RESULTS / f"{key}_{group}.csv", dtype={"id": str}, keep_default_na=False)


def panels(d, group):
    if group == "remaining":
        yield "remaining", d
    elif group == "older":
        yield "earlier", d[d.part.isin(MAIN)]
        yield "transfer", d[~d.part.isin(MAIN)]
    else:
        raise ValueError("Check panels")


def draws(n):
    return np.random.default_rng(8843).multinomial(n, [1 / n] * n, size=5000).astype(float) / n


def contrasts(values, metrics, primary, base, ballots, versus):
    delta = values[base] - values[versus]
    point = delta.mean(0)
    bootstrap = ballots @ delta
    q = np.quantile(bootstrap, [0.025, 0.975, 0.025 / 8, 1 - 0.025 / 8], axis=0)
    for i, score in enumerate(metrics):
        flag = primary and score == "area" and versus in PRIMARY
        lo, hi = q[2:, i] if flag else q[:2, i]
        yield dict(
            method=base,
            other=versus,
            metric=score,
            delta=point[i],
            better=int(np.sum(delta[:, i] > 1e-10)),
            lower=int(np.sum(delta[:, i] < -1e-10)),
            lo=lo,
            hi=hi,
            coverage=1 - 0.05 / (8 if flag else 1),
            nominal_lo=q[0, i],
            nominal_hi=q[1, i],
            primary=int(flag),
        )


def report(group):
    offers = read("route_offers", group)
    total = []
    summary = []
    diff = []
    for panel, d in panels(offers, group):
        for level, w in d.groupby("level"):
            n = len(w)
            if w.id.nunique() != n:
                raise ArithmeticError("Duplicate cases")
            total.append(
                dict(
                    panel=panel,
                    level=level,
                    n=n,
                    empty=(w["count"] == 0).sum(),
                    one=(w["count"] == 1).sum(),
                    eligible=w.eligible.sum(),
                    intervals=w.intervals.sum(),
                    incompatible=w.incompatible.sum(),
                    blocks=w[w.eligible == 1]["count"].mean(),
                    words=w[w.eligible == 1].words_full.mean(),
                )
            )
    write("route_sizes_" + group, total)
    for key, metrics in (("cases", QUALITY), ("error", ERROR)):
        summary = []
        diff = []
        data = read("route_" + key, group)
        for panel, s in panels(data, group):
            for level in LEVELS:
                d = s[s.level == level]
                ids = d.id.unique()
                n = len(ids)
                meta = dict(panel=panel, level=level, n=n)
                values = {}
                for name, w in d.groupby("method", sort=False):
                    if len(w) != n or w.id.nunique() != n:
                        raise ArithmeticError("Inconsistent methods")
                    result = w.loc[:, w.columns[w.columns.get_loc("method") + 1 :]].mean()
                    summary.append(dict(**meta, method=name, **result.to_dict()))
                    values[name] = w.set_index("id").loc[ids, list(metrics)].to_numpy(float)
                b = draws(n)
                for other in values:
                    if other == "paths":
                        continue
                    primary = panel == "remaining" and level != "short" and key == "cases"
                    for result in contrasts(values, metrics, primary, "paths", b, other):
                        diff.append(dict(**meta, **result))
                        if result["metric"] in ("area", "mae") and other in (
                            "direct",
                            "whole",
                            "word",
                        ):
                            print(
                                panel,
                                level,
                                key,
                                other,
                                *(round(result[k] * 100, 4) for k in ("delta", "lo", "hi")),
                                flush=True,
                            )
        suffix = "" if key == "cases" else "_error"
        write("route_summary" + suffix + "_" + group, summary)
        write("route_diff" + suffix + "_" + group, diff)
        if key == "cases" and sum(v["primary"] for v in diff) != (8 if group == "remaining" else 0):
            raise ArithmeticError("Incorrect comparison family")


if __name__ == "__main__":
    report(sys.argv[1])

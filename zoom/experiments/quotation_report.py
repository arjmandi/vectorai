"""Panel-level differences in recovery, with separate accounting for credited words."""

import sys

import numpy as np
import pandas as pd

from .closure_grade import output as opening
from .common import write
from .quotation_grade import saved
from .route_report import draws, panels, read

PRIMARY = (("interval_paths", "uncut"), ("any_paths", "interval_paths"))
SECONDARY = (
    ("interval_paths", "protected"),
    ("interval_paths", "interval_word"),
    ("interval_paths", "interval_direct"),
    ("interval_paths", "prefix"),
    ("interval_paths", "oracle_interval"),
    ("any_paths", "protected"),
    ("any_paths", "any_whole"),
    ("any_paths", "any_direct"),
    ("any_paths", "any_word"),
    ("any_paths", "any_endpoint"),
    ("any_paths", "any_lexical"),
    ("any_paths", "any_singleton"),
    ("any_paths", "prefix"),
    ("any_paths", "greedy"),
    ("any_paths", "density"),
    ("any_paths", "oracle"),
    ("any_paths", "true_field"),
    ("true_field", "oracle"),
    ("oracle", "oracle_interval"),
    ("interval_word", "uncut"),
)
METRICS = ("area", "crop", "words", "first", "late", "empty", "wait", "exact", "worst")


def effect(values, x, y, b, metrics, primary=0):
    d = values[x] - values[y]
    v = b @ d
    width = max(1, primary)
    bounds = np.quantile(v, [0.025, 0.975, 0.025 / width, 1 - 0.025 / width], axis=0)
    for i, score in enumerate(metrics):
        flag = bool(primary and score == "area")
        c = width if flag else 1
        low, high = bounds[2:, i] if flag else bounds[:2, i]
        yield dict(
            method=x,
            other=y,
            metric=score,
            primary=int(flag),
            coverage=1 - 0.05 / c,
            delta=d[:, i].mean(),
            a=values[x][:, i].mean(),
            control=values[y][:, i].mean(),
            up=np.count_nonzero(d[:, i] > 1.0e-10),
            down=np.count_nonzero(d[:, i] < -1.0e-10),
            low=low,
            high=high,
            nominal_low=bounds[0, i],
            nominal_high=bounds[1, i],
        )


def load(group):
    with np.load(saved(group)) as f:
        d = pd.DataFrame({k: f[k] for k in ("id", "level", "part", "runs", "screens", "choices")})
        current = dict(zip(f["method"].tolist(), np.moveaxis(f["response"], 1, 0), strict=True))
        err = dict(zip(f["fields"].tolist(), np.moveaxis(f["errors"], 1, 0), strict=True))
        metrics = f["metrics"].tolist()
        fields = f["diagnostics"].tolist()
    with np.load(opening(group)) as f:
        if not (np.array_equal(d.id, f["id"]) and np.array_equal(d.level, f["level"])):
            raise ValueError("Check prior display order")
        m = f["method"].tolist().index("paths")
        source = f["metrics"].tolist()
        for i, k in enumerate(f["modes"]):
            s = f["score"][:, i, m]
            extra = np.full((len(d), len(metrics)), np.nan)
            for j, label in enumerate(metrics):
                if label in source and label != "exact":
                    extra[:, j] = s[:, source.index(label)]
            # Earlier exact rate and worst shortfall compare to a different feasible universe.
            extra[:, metrics.index("worst")] = np.nan
            extra[:, metrics.index("regret")] = np.nan
            current[str(k)] = extra
    return d, current, err, metrics, fields


def mean(x):
    keep = np.isfinite(x)
    return np.divide(
        np.where(keep, x, 0.0).sum(0),
        keep.sum(0),
        where=keep.any(0),
        out=np.full(x.shape[1], np.nan),
    )


def tables(group):
    d, current, err, metrics, fields = load(group)
    summary = []
    diffs = []
    errors = []
    for panel, p in panels(d, group):
        for level, w in p.groupby("level"):
            n = len(w)
            assert w.id.nunique() == n
            idx = w.index
            meta = dict(panel=panel, level=level, n=n)
            b = draws(n)
            for k, v in current.items():
                values = mean(v[idx])
                summary.append(dict(**meta, method=k, **dict(zip(metrics, values, strict=True))))
            for k, v in err.items():
                errors.append(
                    dict(
                        **meta,
                        method=k,
                        used=(w.runs > 1).sum(),
                        separate=(w.runs >= 3).sum(),
                        **dict(zip(fields, mean(v[idx]), strict=True)),
                    )
                )
            for x, y in PRIMARY + SECONDARY:
                main = panel == "remaining" and level != "short" and (x, y) in PRIMARY
                sel = [
                    column
                    for column in METRICS
                    if np.isfinite(current[y][idx, metrics.index(column)]).all()
                ]
                pick = [metrics.index(column) for column in sel]
                v = {k: current[k][idx][:, pick] for k in (x, y)}
                for r in effect(v, x, y, b, sel, 4 if main else 0):
                    diffs.append(dict(**meta, **r))
                    if r["metric"] == "area" and (
                        (x, y) in PRIMARY or y in ("any_word", "any_direct")
                    ):
                        print(
                            panel,
                            level,
                            x,
                            y,
                            *(round(r[k] * 100, 4) for k in ("delta", "low", "high")),
                            flush=True,
                        )
    if sum(x["primary"] for x in diffs) != (4 if group == "remaining" else 0):
        raise ValueError("Check comparison family")
    write("quotation_summary_" + group, summary)
    write("quotation_diff_" + group, diffs)
    write("quotation_error_" + group, errors)
    work = read("quotation_timing", group)
    data = read("quotation_offers", group)
    merged = work.merge(
        data,
        on=["id", "part", "index", "level", "runs", "words", "masks"],
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(data) == len(work)
    cost = []
    for panel, p in panels(merged, group):
        for column, w in p.groupby("level"):
            cost.append(
                dict(
                    panel=panel,
                    level=column,
                    n=len(w),
                    choices=w.choices.sum(),
                    one=(w.runs == 1).sum(),
                    runs=w.runs.mean(),
                    largest=w.runs.max(),
                    best=w.best.mean(),
                    **w[
                        [
                            "checked",
                            "masks",
                            "disjoint",
                            "build",
                            "field",
                            "solve",
                            "exact",
                            "grade",
                        ]
                    ]
                    .sum()
                    .to_dict(),
                )
            )
    write("quotation_cost_" + group, cost)


if __name__ == "__main__":
    tables(sys.argv[1])

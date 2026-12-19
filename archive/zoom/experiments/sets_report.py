"""Compare aligned and interpolated forecasts under the same decoder and annotation."""

import sys

import numpy as np

from .common import write
from .quotation_report import METRICS, effect, load, mean
from .route_report import draws, panels
from .sets_grade import output

PRIMARY = ("whole", "direct", "any_paths")
OTHER = (
    "sets",
    "contiguous",
    "greedy",
    "density",
    "endpoint",
    "uniform",
    "single",
    "any_word",
    "any_direct",
    "any_endpoint",
    "prefix",
    "oracle",
    "oracle_interval",
    "true_field",
    "interval_paths",
    "any_whole",
    "any_lexical",
)
PAIR = [("paths", m) for m in PRIMARY + OTHER] + [
    ("sets", "direct"),
    ("sets", "any_paths"),
    ("direct", "any_paths"),
    ("direct", "any_word"),
    ("paths.1573", "direct.1573"),
    ("paths.2081", "direct.2081"),
]
ERROR = ("mae", "bias", "disjoint_mae", "disjoint_bias")


def merged(group):
    d, earlier, e_old, metrics, fields = load(group)
    with np.load(output(group)) as f:
        if (
            f["metrics"].tolist() != metrics
            or f["diagnostics"].tolist() != fields
            or not np.array_equal(f["id"], d.id)
            or not np.array_equal(f["level"], d.level)
        ):
            raise ArithmeticError("Incompatible measurements")
        current = dict(zip(f["method"].tolist(), np.moveaxis(f["response"], 1, 0), strict=True))
        err = dict(zip(f["fields"].tolist(), np.moveaxis(f["errors"], 1, 0), strict=True))
    for k in set(PRIMARY + OTHER) - set(current):
        current[k] = earlier[k]
    for k, v in e_old.items():
        err[k if k == "true_field" else "any_" + k] = v
    return d, current, err, metrics, fields


def tables(group):
    d, all_scores, err, metrics, fields = merged(group)
    stats = []
    differences = []
    errors = []
    diagnostics = []
    for panel, p in panels(d, group):
        for level, w in p.groupby("level"):
            n = len(w)
            assert w.id.nunique() == n
            idx = w.index
            meta = dict(panel=panel, level=level, n=n)
            b = draws(n)
            v = {}
            for k, raw in all_scores.items():
                avg = mean(raw[idx])
                stats.append(dict(**meta, method=k, **dict(zip(metrics, avg, strict=True))))
                v[k] = raw[idx][:, [metrics.index(key) for key in METRICS]]
            for a, c in PAIR:
                main = panel == "remaining" and level != "short" and a == "paths" and c in PRIMARY
                for item in effect(v, a, c, b, METRICS, 6 if main else 0):
                    differences.append(dict(**meta, **item))
                    if (
                        item["metric"] == "area"
                        and a in ("paths", "sets")
                        and c in (*PRIMARY, "any_word", "sets")
                    ):
                        print(
                            panel,
                            level,
                            a,
                            c,
                            *(round(item[k] * 100, 4) for k in ("delta", "low", "high")),
                            flush=True,
                        )
            for k, y in err.items():
                errors.append(
                    dict(
                        **meta,
                        method=k,
                        eligible=(w.runs > 1).sum(),
                        separate=(w.runs >= 3).sum(),
                        **dict(zip(fields, mean(y[idx]), strict=True)),
                    )
                )
            for needed, which in ((2, ERROR[:2]), (3, ERROR[2:])):
                ix = w[w.runs >= needed].index
                if len(ix) < 2:
                    continue
                subdraw = draws(len(ix))
                ys = {k: y[ix][:, [fields.index(key) for key in which]] for k, y in err.items()}
                for a, c in [("paths", q) for q in (*PRIMARY, "sets", "true_field", "endpoint")] + [
                    ("sets", "direct")
                ]:
                    for item in effect(ys, a, c, subdraw, which):
                        diagnostics.append(dict(panel=panel, level=level, n=len(ix), **item))
    if sum(z["primary"] for z in differences) != (6 if group == "remaining" else 0):
        raise ValueError("Incorrect comparison family")
    write("sets_summary_" + group, stats)
    write("sets_diff_" + group, differences)
    write("sets_error_" + group, errors)
    write("sets_error_diff_" + group, diagnostics)


if __name__ == "__main__":
    tables(sys.argv[1])

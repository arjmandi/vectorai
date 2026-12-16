"""Score common source and wording tasks after the projections are frozen."""

import csv
import gc
import sys
from time import perf_counter

import numpy as np

from src.beacon import require, visible_only
from src.data import RESULTS
from src.gather import VIEWS, lexical
from src.gather_grade import PANELS, article_rows, comparisons, forecast
from src.gather_model import HOME, Models
from src.velocity_store import check_seals

from .common import write
from .gather_fit import measures
from .iris_service import read
from .nearby_compare import get as bag
from .nearby_data import file_digest
from .value_data import get


def fetch(stem):
    with (RESULTS / f"gather_{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def access(view):
    require(
        set(r["inventory"] for r in fetch("models")) == {file_digest(HOME / "models.json")},
        "New predictor",
    )
    return Models(view)


def run_panel(panel):
    y, _, stream = read(panel)
    data, stats = measures(panel, y, stream)
    np.save(HOME / ("tokens-" + panel + ".npy"), data)
    lex = lexical(y, stream)
    a, paid, grades = get(panel)
    require(all(np.array_equal(y[k], z) for k, z in visible_only(a).items()), "New inputs")
    raw = paid[:, :, -1, :7].astype(float)
    obs = bag("bag").observe(y, stream)
    estimates = {"bag": forecast(obs, raw)}
    del obs
    for v in VIEWS:
        m = access(v)
        t = perf_counter()
        obj = m.observe(y, stream, data, lex)
        stats[v + "_opened"] = perf_counter() - t
        estimates[v] = forecast(obj, raw)
        del obj
        gc.collect()
    rows = article_rows(
        panel,
        y,
        data[:, :, 0],
        estimates,
        grades["source"],
        grades["grade"][:, :, [0, 4], 1].astype(float),
        grades["cluster"],
    )
    print(panel, len(rows), stats["all_seconds"], stats["top_changed"], flush=True)
    return rows, stats


def main():
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    check_seals(
        "GATHER-PLAN",
        "GATHER-FIELD-PLAN",
        "GATHER-FIT-CODE",
        "GATHER-FIT",
        "GATHER-CODE",
        "GATHER-MODELS",
        "GATHER-GRADE-CODE",
    )
    if len(sys.argv) == 1:
        rows = []
        times = []
        for panel in PANELS:
            r, s = run_panel(panel)
            rows.extend(r)
            times.append(s)
            gc.collect()
        write("gather_articles", rows)
        write("gather_timing", times)
    else:
        check_seals("GATHER-GRADE")
    result = comparisons(fetch("articles"))
    for stem, t in zip(("summary", "paired"), result, strict=True):
        if len(sys.argv) == 1:
            write("gather_" + stem, t)
        else:
            for a, b in zip(fetch(stem), t, strict=True):
                require(
                    set(a) == set(b)
                    and all(
                        a[k] == v
                        if isinstance(v, str)
                        else np.isclose(float(a[k]), v, rtol=0.0, atol=2.0e-12)
                        for k, v in b.items()
                    ),
                    "Different grade",
                )
        print(stem, len(t), flush=True)


if __name__ == "__main__":
    main()

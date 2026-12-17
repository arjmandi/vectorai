from collections import defaultdict

import numpy as np
import pytest

from experiments import bend_read as read
from experiments import bend_report as report
from experiments.orient_read import POINTS, request
from experiments.orient_report import by
from src.beacon_stats import draws
from src.bend import DIM, SIZE, STEPS, TRIALS, Source, arrays, coefficients
from src.orient import normalize
from src.orient_compare import design


def stringify(data):
    return [{k: str(v) for k, v in row.items()} for row in data]


def test_audit_prices_and_limits(monkeypatch):
    books = ["1404", "20"]
    rng = np.random.default_rng(42)
    rows = defaultdict(list)
    meta = []
    old = []
    compilers = []
    fitted = []
    for bid, n in zip(books, [3, 4], strict=True):
        cs = [
            Source(
                normalize(rng.normal(size=(k + 18, DIM))),
                rng.integers(1, 32, k + 18),
                rng.uniform(-3.0, 3.0, k + 18),
            )
            for k in range(n)
        ]
        keys = [(j, k) for j in range(n) for k in range(2)]
        t = np.array([request("val", bid, j, k) for j, k in keys])
        z = normalize(rng.normal(size=(len(t), DIM)))
        prior = {k: np.stack([design(c, k) for c in cs]) for k in ("adaptive", "unit8")}
        controls = {f"unit{k}": coefficients(cs, k) for k in TRIALS}
        data = read.book("val", bid, cs, arrays(cs), prior, controls, (t, z, keys), read.REPEATS)
        for k, r in data.items():
            rows[k].extend(stringify(r))
        meta.append(dict(book=bid, requests=len(t), seconds=0.1))
        for u in POINTS:
            y = z @ np.vstack([c.full([u]) for c in cs]).T
            for (j, k), w in zip(keys, y.argmax(1), strict=True):
                rows["orient_val_profiles"].extend(
                    stringify(
                        [
                            dict(
                                book=bid,
                                chapter=j + 1,
                                reference=k + 1,
                                setting=u,
                                top=int(w == j),
                                address=int(w) + 1,
                            )
                        ]
                    )
                )
        for name, pre in prior.items():
            fitted.append(
                dict(
                    kind=name,
                    book=bid,
                    n=n,
                    bytes=pre.nbytes,
                    read=0.001,
                    compile=0.01,
                    save=0.002,
                    reopen=0.003,
                )
            )
        for name, size in [("curve", SIZE * n), *((k, v.nbytes) for k, v in controls.items())]:
            compilers.append(
                dict(
                    method=name,
                    book=bid,
                    n=n,
                    bytes=size,
                    read=0.001,
                    compile=0.01,
                    save=0.002,
                    reopen=0.003,
                )
            )

    def fake(name):
        return iter(rows[name])

    monkeypatch.setattr(report, "load", fake)
    weights = draws([2], 42, 5)
    groups = by(rows["points"], "method")
    paths = rows["paths"]
    report.seal_path("", paths, groups["adaptive"])
    for r in groups["analytic"]:
        old.append(
            dict(r, method="adaptive", answer=r["actual"], choice=r["winner"], certified=r["proof"])
        )
    points, limits = report.point_table("val", groups, old, books, weights)
    assert len(limits) == 4 * len(report.POINT)
    bybook, summary = report.path_table("val", paths, books, weights)
    assert len(bybook) == 2 and len(summary) > 0
    levels, uniform = report.level_table("val", "", paths)
    assert levels[-1]["coverage"] == sum(int(k["resolved"]) for k in paths) / (len(paths) * STEPS)
    assert len(uniform) == 10
    raster = report.raster_table("val", "", paths)
    assert len(raster) == 3
    report.reference_settings("val", books, paths, weights)
    stamps = report.timing("val", books, rows["times"], points, compilers, meta, fitted)
    prices, reuse = report.prices("val", stamps, points)
    assert prices[0]["ratio"] == 1 and len(reuse) == 3
    rows["leaves"][0]["right"] = "0"
    with pytest.raises(ValueError):
        report.seal_path("", paths, groups["adaptive"])

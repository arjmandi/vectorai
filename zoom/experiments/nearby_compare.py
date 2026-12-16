"""Record the observation forecasts on design examples. Public replay needs article sums only."""

import csv
import sys
from time import perf_counter

import numpy as np

from src.beacon import require
from src.chime_fit import positions
from src.data import RESULTS
from src.nearby import KINDS, VIEWS
from src.nearby_grade import analyze, record
from src.nearby_model import HOME, Estimates, Models
from src.velocity_store import check_seals

from .common import write
from .nearby_data import design_set, file_digest


def records(stem):
    with (RESULTS / f"nearby_{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def get(view):
    stats = records("fit")
    require(
        len(stats) == 18
        and set(r["inventory"] for r in stats) == {file_digest(HOME / "models.json")},
        "Unknown weights",
    )
    return Models(view)


def times(f):
    y = f()
    samples = []
    for _ in range(5):
        t = perf_counter()
        z = f()
        samples.append(perf_counter() - t)
        if isinstance(y, Estimates):
            require(
                all(np.array_equal(v, z.values[k]) for k, v in y.values.items()), "Changed opening"
            )
        else:
            require(np.array_equal(y, z), "Nondeterministic")
    return y, float(np.median(samples))


def run():
    check_seals("NEARBY-PLAN", "NEARBY-FIT-CODE", "NEARBY-FIT", "NEARBY-CHECK-CODE")
    d, articles = design_set()
    rows = []
    measurements = []
    ix = positions(d.y)
    raw = d.paid.reshape(-1, 7)
    for view in VIEWS:
        m = get(view)
        if view in KINDS:
            extra, encoding = times(lambda view=view: d.streams.features(d.y, view))
        else:
            extra, encoding = None, 0.0
        x, before = times(lambda m=m, extra=extra: Estimates(m, d.y, extra))
        paid, after = times(lambda x=x: x.after(*ix, raw))
        forecasts = dict(**x.values, paid=paid.reshape(-1, 8))
        take = np.random.default_rng(4118).permutation(len(raw))[:256]
        require(
            np.array_equal(paid[take], x.after(ix[0][take], ix[1][take], raw[take])),
            "Unbought information",
        )
        rows.extend(record(view, d, articles, forecasts))
        measurements.append(
            dict(
                view=view,
                requests=len(articles),
                sites=len(raw),
                features=x.sites.shape[1],
                shared=x.shared.shape[1],
                lexical_bytes=extra.nbytes if extra is not None else 0,
                table_bytes=x.sites.nbytes + x.shared.nbytes,
                words_seconds=encoding,
                opening_seconds=before,
                paid_seconds=after,
            )
        )
        print(view, round(encoding, 4), round(before, 4), round(after, 4), flush=True)
    write("nearby_articles", rows)
    write("nearby_timing", measurements)


def replay(export=False):
    a = records("articles")
    tables = analyze(a)
    for filename, saved in zip(("accuracy", "changes"), tables, strict=True):
        if export:
            write("nearby_" + filename, saved)
        given = records(filename)
        require(len(given) == len(saved), "Incorrect number of results")
        for r, q in zip(given, saved, strict=True):
            require(
                set(r) == set(q)
                and all(
                    v == r[k] if isinstance(v, str) else abs(float(r[k]) - float(v)) < 1e-12
                    for k, v in q.items()
                ),
                "Different estimates",
            )
    print("verified", len(a), "totals", *(len(t) for t in tables))


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        run()
        replay(True)
    elif not sys.argv[1:]:
        replay()
    else:
        raise ValueError("Use export to rebuild or omit it to verify")

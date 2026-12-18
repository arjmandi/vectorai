"""Retain numerical predictions of the quotation. Never open a reference in this step."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten_bank import assemble
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, choice, join_outputs
from src.petal import check
from src.tulip import digest, path, save
from src.tulip_forecast import STEPS, indices, readings, validate
from src.tulip_model import intervals, region, regional_example
from src.tulip_read import read
from src.velocity_store import check_seals

from .common import write
from .magnolia_predict import fetch as previous
from .rooted_data import tab
from .tulip_fit import Model, baseline, catalogue, sources


def acquire(models, clauses, rows, cols, slot, signals, method):
    x = intervals(clauses, rows, cols, slot, signals, method)
    return assemble((len(rows),), x, models.predict(method, "extent", x))


def forecast(data, schedule, models, earlier, audit=False):
    _, d, z, _, slot, _, shelf, *_ = data
    observed = readings(schedule)
    stage = baseline(data)
    scores = {}
    top = {}
    for k, (method, level) in STEPS.items():
        name = k.replace("pulse", "slope")
        if name == k:
            f = regional_example(stage, slot, observed[level], region(method))
            pred = join_outputs({tag: models.predict(region(method), tag, f) for tag in TARGETS})[
                "mix"
            ]
            sites, _ = choice(pred, keep=8)
            top[k] = sites
            scores[k] = np.take_along_axis(pred, sites, axis=1)
        else:
            top[k] = top[name]
            scores[k] = scores[name]
    top["margin"] = z["keep"]
    ids = np.arange(30)[:, None]
    check(np.array_equal(slot[ids, top["margin"]].ravel(), np.arange(240)))
    scores["margin"] = np.array([c.signal[-1, -1] for c in observed[0]]).reshape(30, 8)
    rows, cols, at = indices(slot.shape, top)
    base = geometry(shelf)
    common = catalogue(data, base, rows, cols)
    out = {}
    work = dict(union=len(rows), conditional=len(common.x), separate=int(audit))
    for key, (method, level) in STEPS.items():
        available = observed[level]
        pred = acquire(models, common, rows, cols, slot, available, method)
        if audit:
            for probe in (key, "margin") if key == "whole" else (key,):
                a, b, _ = indices(slot.shape, {probe: top[probe]})
                single = acquire(models, catalogue(data, base, a, b), a, b, slot, available, method)
                for tag in ("mass", "extent", "kept", "size"):
                    check(np.array_equal(pred[tag][at[a, b]], single[tag]), probe + " " + tag)
        for k in (key, "margin") if key == "whole" else (key,):
            pos = at[ids, top[k]]
            check((pos >= 0).all())
            out[k + "_ids"] = top[k]
            out[k + "_location"] = scores[k]
            out[k + "_span"] = pred["extent"][pos]
            out[k + "_mass"] = pred["mass"][pos]
            work[k + "_kept"] = float(pred["kept"][pos].mean())
    for tag in ("location", "ids"):
        out["prior_" + tag] = earlier["integral_" + tag]
    for tag in ("span", "mass"):
        out["prior_" + tag] = earlier["integral_exact_" + tag]
    return validate(out, shelf), work


def fetch(m, r):
    f = path(m["book"], "spans")
    check(m["book"] == r["book"] and m["input"] == r["input"] and digest(f) == r["sha"])
    with np.load(f) as z:
        return dict(z)


def main(split):
    check(split in ("val", "test"))
    check_seals(
        "TULIP-DECISION-PLAN",
        "TULIP-FORECAST-CODE",
        "MAGNOLIA-" + split.upper() + "-SPANS",
        "MAGNOLIA-FORECAST-CODE",
        "MAGNOLIA-SELECTED",
    )
    check(tab("magnolia_choice")[0]["policy"] == "integral_exact_100_0__coupled")
    models = Model()
    timer = clock()
    records = []
    for i, ((data, s, obs), base) in enumerate(
        zip(sources(split), tab("magnolia_" + split + "_spans"), strict=True)
    ):
        m = data[0]
        book = m["book"]
        out, info = forecast(data, s, models, previous(m, base), i == 0)
        f = path(book, "spans")
        sha = save(f, out)
        row = dict(
            split=split,
            book=book,
            input=m["input"],
            observations=obs["sha"],
            previous=base["sha"],
            questions=30,
            **info,
            bytes=f.stat().st_size,
            seconds=clock() - timer,
            sha=sha,
        )
        restored = fetch(m, row)
        check(
            out.keys() == restored.keys() and all(np.array_equal(out[k], restored[k]) for k in out)
        )
        records.append(row)
        print(
            split,
            i + 1,
            book,
            info["union"],
            info["conditional"],
            round(row["seconds"], 2),
            flush=True,
        )
        timer = clock()
    write("tulip_" + split + "_spans", records)
    check(read(split + "_spans")[-1]["sha"] == records[-1]["sha"])
    print("verified", split, len(records), sum(x["union"] for x in records))


if __name__ == "__main__":
    main(sys.argv[1])

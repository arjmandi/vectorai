"""Reopen all views, inspect physical text and choose the two development diagnostics."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_grade import META, evaluate
from src.data import RESULTS
from src.guten import check
from src.mimosa import HOME
from src.mimosa_grade import CERTS, LABELS, PARTS, book, inspect, selection
from src.mimosa_views import MASS, PLANS, POLICIES
from src.sumac_data import table
from src.tulip import save
from src.tulip_grade import diagnostics
from src.velocity_store import check_seals

from .guten_data import catalog
from .mimosa_reader import commit


def location(part):
    check(part in PARTS)
    return RESULTS / ("mimosa_" + part + "_books.npz")


def restore(part):
    with np.load(location(part)) as z:
        result = inspect(dict(z), part)
    check(result["books"].tolist() == [int(m["book"]) for m in catalog(part)])
    return result


def grade(part, act):
    from .guten_enroll import targets
    from .guten_marks import labels
    from .mimosa_views import open_views, seal

    seal(part)
    check_seals(
        "MIMOSA-" + part.upper() + "-VIEWS", "GUTEN-MATCH", "AZALEA-GRADE-CODE", "TULIP-GRADE-CODE"
    )
    keys = labels(part)
    results, books, bounds, hits = [], [], [], []
    for meta, row in zip(catalog(part), table("mimosa_" + part + "_views"), strict=True):
        start = clock()
        check(meta["book"] == row["book"] and meta["input"] == row["identity"])
        v = open_views(row)
        shelf, marks, task = targets(meta, keys)
        panel, lost, ceil, count = evaluate(shelf, marks, task, v, POLICIES)
        extra = diagnostics(shelf, v, POLICIES)
        stats = book(v, panel, lost, ceil, extra)
        results.append(stats)
        books.append(int(meta["book"]))
        hits.append(panel[:, :, :, 0])
        entry = dict(book=books[-1], n=30, views=panel[:, :, :, 0].size, unique=count)
        for i, k in enumerate(("plain", "guard", "whole")):
            entry.update({k + "_" + s: a for s, a in zip(META, ceil[:, i].sum(0), strict=True)})
        bounds.append(entry)
        print(part, act, len(books), books[-1], count, round(clock() - start, 3), flush=True)
    records = {k: np.stack([r[k] for r in results]) for k in results[0]}
    records.update(
        books=np.array(books),
        names=np.asarray(POLICIES),
        plans=np.asarray(PLANS),
        checks=np.asarray(CERTS),
        labels=np.asarray(LABELS),
        columns=np.asarray(MASS),
    )
    inspect(records, part)
    y = np.stack(hits)
    check(np.array_equal(records["totals"][..., 0], y.sum(1)))
    private = HOME / (part + "-scores.npz")
    check(location(part).exists() == private.exists() == (act == "verify"))
    stamp = save(location(part), records)
    secret = save(private, dict(books=records["books"], names=records["names"], hits=y.astype("B")))
    row = dict(
        public=stamp,
        private=secret,
        books=len(books),
        requests=len(books) * 30,
        views=y.size,
        distinct=sum(r["unique"] for r in bounds),
        bytes=private.stat().st_size,
    )
    commit("mimosa_" + part + "_record", [row], act)
    commit("mimosa_" + part + "_bounds", bounds, act)


def run(part, act):
    check(act in ("export", "verify", "replay") and part in PARTS)
    check_seals("MIMOSA-VIEWS-PLAN", "MIMOSA-GRADE-CORE", "MIMOSA-GRADE-CODE")
    if part == "test":
        check_seals("MIMOSA-VAL-GRADED")
    if act != "export":
        check_seals("MIMOSA-" + part.upper() + "-GRADED")
    if act != "replay":
        grade(part, act)
    data = restore(part)
    if part == "val":
        choice = selection(data["totals"][..., 0].sum(0))
        commit("mimosa_decision", [choice], act)
        print(choice, flush=True)
    print("verified", part, act, data["totals"].shape, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

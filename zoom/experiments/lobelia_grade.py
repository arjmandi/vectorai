"""Exact outcomes on fixed denominators. Public numerical replay needs no private inputs."""

import sys
from dataclasses import replace

import numpy as np

from src.begonia_grade import methods
from src.calendula_grade import policies as earlier
from src.clover_grade import aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.hibiscus_grade import policies as refits
from src.lobelia import panel
from src.lobelia_grade import check_counts, collisions, comparison, pairs, policies, summary
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .calendula_fit import names
from .calendula_grade import baselines
from .common import write
from .lobelia_read import ARMS, read


def historical():
    reports = []
    for stem, pol in (("begonia", methods()), ("calendula", earlier(names()))):
        with np.load(RESULTS / (stem + "_passages.npz")) as f:
            d = {k: f[k] for k in ("count", "values", "all_three", "moves", "open")}
        verify(d)
        reports.append((pol, d))
    return [*reports, *baselines()]


def canonical():
    check_seals("HIBISCUS-CANONICAL-GRADED")
    with np.load(RESULTS / "hibiscus_canonical_passages.npz") as f:
        d = {k: f[k] for k in ("count", "values", "all_three", "moves", "open")}
    verify(d)
    return [replace(k, model="canonical") for k in refits()], d


def capture():
    from .lilac_inputs import dataset

    z = np.stack([read(k, "test") for k in ARMS], axis=2)
    raw = dataset("test")
    vote = z.argmax(-1)
    d = aggregate(raw, vote)
    d.update(pairs(raw, z))
    d["limits"] = collisions(raw, panel("test"), vote)
    return d


def replay(d):
    extra = {k: d.pop(k) for k in ("pairs", "pop", "limits")}
    verify(d)
    now = policies(ARMS)
    limits = check_counts(d, extra)
    historical_ = historical()
    return dict(
        summary=summaries(now, d, "test"),
        changes=summary(ARMS, extra),
        limits=limits,
        paired=comparison(ARMS, [(now, d), *historical_], extra, canonical()),
    )


def execute(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "LOBELIA-PLAN",
        "LOBELIA-FIT-PLAN",
        "LOBELIA-GRADE-PLAN",
        "LOBELIA-CORE",
        "LOBELIA-COUNTS",
        "LOBELIA-READ-CODE",
        "LOBELIA-GRADE-CODE",
        "LOBELIA-TRAIN-CODE",
        "LOBELIA-NET",
        "BEGONIA-GRADED",
        "BEGONIA-COUNTS",
        "CALENDULA-GRADED",
        "HIBISCUS-ARCHIVE-GRADED",
    )
    if act != "export":
        check_seals("LOBELIA-GRADED")
    path = RESULTS / "lobelia_passages.npz"
    if act != "replay":
        for k in ARMS:
            check_seals("LOBELIA-" + k.upper() + "-READ")
        check(path.exists() or act == "export")
        print(act, save(path, capture()), flush=True)
    with np.load(path) as a:
        d = dict(a)
    for k, v in replay(d).items():
        name = "lobelia_" + k
        if act == "export":
            write(name, v)
        check(table(name) == [{q: str(t) for q, t in r.items()} for r in v])
        print(name, len(v), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])

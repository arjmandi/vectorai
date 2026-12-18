"""Score frozen decisions, verify them twice, and enable independent public reanalysis."""

import sys

import numpy as np

from src.begonia_grade import arrange, comparison, counts, methods, pricing, validate
from src.calendula_grade import detail, policies
from src.clover_grade import aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .begonia_source import output
from .calendula_fit import names
from .calendula_grade import baselines

EXTRA = ("detail", "scope", "denom", "unknown_count", "knocked")


def capture():
    from .begonia_decide import served
    from .calendula_fit import read
    from .lilac_inputs import dataset

    a = served()
    votes, prior, binary = arrange(a, read()["votes"], names())
    raw = dataset("test")
    d = aggregate(raw, votes)
    d.update(counts(raw, votes, prior, binary))
    return d


def replay(d):
    extra = {k: d.pop(k) for k in EXTRA}
    verify(d)
    current = methods()
    with np.load(RESULTS / "calendula_passages.npz") as f:
        previous = {k: f[k] for k in ("scope", "denom")}
        old = {k: f[k] for k in d}
    reports = [(current, d), (policies(names()), old), *baselines()]
    validate(d, extra, reports)
    picks = table("begonia_picks")
    detail_rows = detail(current, extra)
    for r, u in zip(detail_rows, extra["knocked"].T.ravel(), strict=True):
        r["binary_displaced"] = int(u)
    out = dict(summary=summaries(current, d, "test"), details=detail_rows, prices=pricing(current))
    out["paired"] = comparison(reports, extra, previous, picks)
    return out


def execute(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "BEGONIA-PLAN",
        "BEGONIA-OBJECTIVE",
        "BEGONIA-OFFER",
        "BEGONIA-DECISION",
        "BEGONIA-SELECTED",
        "BEGONIA-PREDICTIONS",
        "BEGONIA-GRADE-CODE",
        "BEGONIA-COUNTS",
        "CALENDULA-GRADED",
        "CALENDULA-CORE",
        "CALENDULA-GRADE-CODE",
        "HIBISCUS-ARCHIVE-GRADED",
        "HIBISCUS-GRADE-CODE",
    )
    if act != "export":
        check_seals("BEGONIA-GRADED")
    path = RESULTS / "begonia_passages.npz"
    if act != "replay":
        check(path.exists() or act == "export")
        print(act, save(path, capture()), flush=True)
    with np.load(path) as a:
        d = dict(a)
    for key, rows in replay(d).items():
        output(key, rows, act == "export")


if __name__ == "__main__":
    execute(*sys.argv[1:])

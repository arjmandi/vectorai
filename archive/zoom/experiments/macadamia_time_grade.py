"""Independent check of physically delivered quality at two clocks and both thresholds."""

import sys

import numpy as np

from src import mango, pecan_complete, quince
from src.cashew import load
from src.cashew_grade import value
from src.data import RESULTS
from src.guten import check
from src.macadamia_time import PROGRAMS
from src.macadamia_time_audit import COSTS, review
from src.macadamia_time_grade import NAMES, reports, summarize
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .ash_grade import sets
from .ash_read import population
from .common import score, tokens, write


def draw_reference():
    check_seals("CASHEW-GRADED")
    with np.load(RESULTS / "cashew_draws.npz") as a:
        return {k: a[k] for k in ("reference", "valid", "count")}


def context():
    check_seals("CASHEW-GRADE-PLAN", "CASHEW-GRADE-CORE", "CASHEW-GRADE-CODE", "PECAN-GROUPS")
    docs, asks = load("check")
    cluster = pecan_complete.groups(asks)
    data, index = population("check")
    check(docs == list(data.docs) and asks == [data.queries[j] for j in index])
    original = mango.reopen("check")
    q = quince.reopen("check")
    mask = sets(original["ids"] == data.labels[index, None], q["opening"])
    check(
        np.array_equal(index, original["item"])
        and mask["late"].sum() == 77
        and mask["hard"].sum() == 27
    )
    return data, index, mask, cluster


def grades(data, index, mask, cluster, pts):
    raw = np.stack(
        [np.stack([value(q[:, :3], data, index, mask, score) for q in repeat]) for repeat in pts]
    )
    count, scores = summarize(raw, cluster, mask["late"], mask["hard"])
    return count, scores


def capture():
    rows, pts, audit, drift = review("check", load("check"), tokens, load("pilot"))
    for name, v in (("audit", audit), ("drift", drift)):
        check(
            table("macadamia_check_time_" + name)
            == [{k: str(x) for k, x in row.items()} for row in v]
        )
    count, scores = grades(*context(), pts)
    cost = np.asarray(
        [[[float(rows[r, t][0][k]) for k in COSTS] for r in (1, 2)] for t in PROGRAMS]
    )
    return dict(names=np.asarray(NAMES), count=count, scores=scores, cost=cost)


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "MACADAMIA-TIME-GRADE-PLAN",
        "MACADAMIA-TIME-GRADE-CORE",
        "MACADAMIA-TIME-GRADE-CODE",
        "MACADAMIA-TIME-CHECK",
        "MACADAMIA-TIME-CHECK-AUDIT",
        "MACADAMIA-TIME-AUDIT-CORE",
        "MACADAMIA-TIME-AUDIT-CODE",
    )
    if act != "export":
        check_seals("MACADAMIA-TIME-GRADED")
    path = RESULTS / "macadamia_time_articles.npz"
    if act != "replay":
        data = capture()
        check(act == "export" or path.exists())
        print("hash", save(path, data), flush=True)
    with np.load(path) as a:
        out = reports(dict(a), draw_reference())
    for k, data in out.items():
        name = "macadamia_time_" + k
        if act == "export":
            write(name, data)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in data])
        print("verified", name, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

"""First-queue selection. Second queue sees only locked roles, rankings and continuations."""

import sys

import numpy as np

from src import mango, papaya, papaya_order
from src.data import RESULTS
from src.guten import check
from src.mango_grade import denominators
from src.mango_replay import REFERENCE, paid
from src.papaya_grade import Study
from src.papaya_stats import cheapest, intervals, roster, selection
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .quince_fixed import load, outcomes, prior


def reopen(stage):
    with np.load(RESULTS / ("papaya_" + stage + "_articles.npz")) as f:
        return dict(f)


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify", "replay"))
    check_seals(
        "PAPAYA-PLAN",
        "PAPAYA-ORDER-PLAN",
        "PAPAYA-PRECISION-PLAN",
        "PAPAYA-CORE",
        "PAPAYA-ORDER-CODE",
        "PAPAYA-GRADE-CODE",
        "PAPAYA-" + stage.upper() + "-ORDERS",
        "PAPAYA-" + stage.upper() + "-PATHS",
        "QUINCE-" + stage.upper() + "-FIXED",
        "QUINCE-FIXED-CODE",
        "MANGO-GRADE-CODE",
    )
    if action != "export":
        check_seals("PAPAYA-" + stage.upper() + "-GRADED")
    selected = None
    if stage == "check":
        check_seals("PAPAYA-TUNE-GRADED")
        selected = selection(reopen("tune"))
    prefix = "papaya_" + stage + "_"
    previous = prior(stage)
    limit = previous["limit"]
    ref = previous["values"][REFERENCE].sum(0)[:4] / denominators(limit)[:4]
    if action != "replay":
        from src import quince

        d = mango.reopen(stage)
        a = quince.reopen(stage)
        p = papaya.reopen(stage)
        x = papaya_order.reopen(stage)
        raw, cost = paid(stage, d)
        scores, group, cluster = outcomes(stage, d, a, raw)
        book = Study.load(d, p, x, scores, group, cluster, limit)
        print("outcomes", stage, len(cluster), flush=True)
        measured = book.record(selected, ref)
        save(RESULTS / (prefix + "articles.npz"), measured)
        print("recorded", stage, len(measured["selected"]), flush=True)
    data = reopen(stage)
    if selected is not None:
        check(selected == selection(data))
    old, counts = load(stage)
    check(np.array_equal(counts, limit) and np.array_equal(data["limit"], limit))
    fixed = np.concatenate([old, data["fixed"]])
    del old
    cert = cheapest(stage, limit, fixed)
    rows = roster(stage, limit, data, fixed, cert)
    pairs = intervals(stage, limit, data, fixed, previous)
    for key, body in (("costs", cert), ("scores", rows), ("paired", pairs)):
        if action == "export":
            write(prefix + key, body)
        check(table(prefix + key) == [{k: str(v) for k, v in row.items()} for row in body])
        print("verified", stage, action, key, len(body), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

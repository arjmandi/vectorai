"""Train only on the first queue. Verify all charged decisions inside paired draws."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.lychee import reopen as ledger
from src.lychee_grade import Study, selection
from src.lychee_stats import intervals, scores
from src.mango_grade import denominators
from src.papaya_stats import cheapest
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import get_book, panel, prior
from .quince_fixed import load


def reopen(stage):
    with np.load(RESULTS / ("lychee_" + stage + "_articles.npz")) as f:
        return dict(f)


def bounds(stage, data):
    old, counts = load(stage)
    check(np.array_equal(counts, data["limit"]))
    fixed = np.concatenate([old, data["fixed"]])
    del old
    cert = cheapest(stage, counts, fixed)
    check(
        table("papaya_" + stage + "_costs") == [{k: str(v) for k, v in row.items()} for row in cert]
    )
    return {row["tolerance"]: row["upper"] for row in cert}


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    check_seals(
        "LYCHEE-PLAN",
        "LYCHEE-CORE",
        "LYCHEE-BIDS-CODE",
        "LYCHEE-GRADE-CODE",
        "LYCHEE-" + stage.upper() + "-BIDS",
        "GUAVA-" + stage.upper() + "-GRADED",
    )
    if action == "verify":
        check_seals("LYCHEE-" + stage.upper() + "-GRADED")
    locked = None
    if stage == "check":
        check_seals("LYCHEE-TUNE-GRADED")
        locked = selection(reopen("tune"))
    earlier = prior(stage)
    book = get_book(stage, earlier["limit"])
    study = Study(book, ledger(stage))
    prices = bounds(stage, earlier)
    w, counts, p, anchor = panel(stage, earlier)
    ref = anchor.sum(0)[:4] / denominators(book.limit)[:4]
    print("prepared", stage, len(book.cluster), prices, flush=True)
    prefix = "lychee_" + stage + "_"
    data = study.record(locked, ref)
    save(RESULTS / (prefix + "articles.npz"), data)
    x = reopen(stage)
    if locked is not None:
        check(locked == selection(x) and "totals" not in x)
    rows = scores(stage, x, anchor, prices)
    print("chosen", stage, len(selection(x)), len(rows), flush=True)
    pairs, movement = intervals(stage, study, x, earlier, w, counts, p, anchor)
    for key, body in (("scores", rows), ("paired", pairs), ("allocation", movement)):
        stem = prefix + key
        if action == "export":
            write(stem, body)
        check(table(stem) == [{k: str(v) for k, v in row.items()} for row in body])
        print("verified", stage, action, key, len(body), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

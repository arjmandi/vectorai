"""Reprice every MINT competitor and compare allocations with identical local choices."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mango_grade import denominators
from src.mint_grade import selection
from src.nectarine import reopen as offers
from src.nectarine_grade import Study, compare, scores
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import prior
from .mint_grade import fixed_panel, prepare


def reopen(stage):
    with np.load(RESULTS / ("nectarine_" + stage + "_articles.npz")) as f:
        return dict(f)


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "NECTARINE-PLAN",
        "NECTARINE-RULES-PLAN",
        "NECTARINE-CORE",
        "NECTARINE-SIGNAL-CODE",
        "NECTARINE-COUNTS-PLAN",
        "NECTARINE-" + uid + "-SIGNALS",
        "NECTARINE-GRADE-CORE",
        "NECTARINE-GRADE-CODE",
        "MINT-CORE",
        "MINT-GRADE-CORE",
        "MINT-GRADE-CODE",
        "MINT-" + uid + "-GRADED",
        "GUAVA-CORE",
        "APRICOT-CORE",
        "LYCHEE-GRADE-CODE",
    )
    if action == "verify":
        check_seals("NECTARINE-" + uid + "-GRADED")
    locked = None
    if stage == "check":
        check_seals("NECTARINE-TUNE-GRADED")
        locked = selection(reopen("tune"))
    earlier = prior(stage)
    before = prepare(stage, earlier["limit"])
    study = Study.make(before, offers(stage))
    print("prepared", stage, len(study.book.cluster), flush=True)
    w, counts, panel, anchor, price = fixed_panel(stage, before, earlier["fixed"])
    check(
        table("mint_" + stage + "_costs") == [{k: str(v) for k, v in row.items()} for row in price]
    )
    prices = {r["tolerance"]: r["upper"] for r in price}
    print("priced", stage, prices, flush=True)
    ref = anchor.sum(0)[:4] / denominators(study.book.limit)[:4]
    data = study.record(locked, ref)
    stem = "nectarine_" + stage + "_"
    save(RESULTS / (stem + "articles.npz"), data)
    x = reopen(stage)
    if locked is not None:
        check(locked == selection(x) and "totals" not in x)
    rows = scores(stage, x, anchor, prices)
    print("selected", stage, len(selection(x)), flush=True)
    pairs, allocation = compare(stage, study, x, w, counts, panel, anchor)
    for k, item in (("scores", rows), ("paired", pairs), ("allocation", allocation)):
        name = stem + k
        if action == "export":
            write(name, item)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in item])
        print("verified", stage, action, k, len(item), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

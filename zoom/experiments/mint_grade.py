"""Grade the prepared MINT returns with all corresponding fixed policies in competition."""

import sys

import numpy as np

from src import lychee, mango, mint_rules, papaya, papaya_order, quince
from src.data import RESULTS
from src.guten import check
from src.lychee_grade import Study as Base
from src.mango_grade import denominators
from src.mango_replay import REFERENCE, paid
from src.mint_grade import Study, selection
from src.mint_stats import compare, frontier, scores
from src.papaya_grade import Study as Book
from src.quince_stats import matrix
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import prior
from .lychee_grade import reopen as previous
from .quince_fixed import load, outcomes


def reopen(stage):
    with np.load(RESULTS / ("mint_" + stage + "_articles.npz")) as f:
        return dict(f)


def prepare(stage, limit):
    d = mango.reopen(stage)
    raw, _ = paid(stage, d)
    graded, group, cluster = outcomes(stage, d, quince.reopen(stage), raw)
    order = papaya_order.reopen(stage)
    book = Book.load(d, papaya.reopen(stage), order, graded, group, cluster, limit)
    base = Base(book, lychee.reopen(stage))
    return Study.load(base, mint_rules.reopen(stage), graded, group, order, previous(stage))


def fixed_panel(stage, study, previous_fixed):
    fixed, limit = load(stage)
    check(np.array_equal(limit, study.book.limit))
    prior = np.concatenate([fixed, previous_fixed])
    del fixed
    board, unique = study.fixed(prior)
    del prior
    seen = table("mint_" + stage + "_rules")
    check(np.array_equal(unique.ravel(), [int(r["unique"]) for r in seen]))
    older = {float(r["tolerance"]): float(r["upper"]) for r in table("papaya_" + stage + "_costs")}
    price = frontier(stage, limit, board, older)
    w, counts, panel = matrix(limit, board)
    return w, counts, panel, board[REFERENCE].copy(), price


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "MINT-PLAN",
        "MINT-CORE",
        "MINT-RULES-PLAN",
        "MINT-RULES-CORE",
        "MINT-RULES-CODE",
        "MINT-" + uid + "-RULES",
        "LYCHEE-GRADE-CODE",
        "LYCHEE-" + uid + "-GRADED",
        "LYCHEE-" + uid + "-BIDS",
        "LYCHEE-CORE",
        "GUAVA-CORE",
        "QUINCE-FIXED-CODE",
        "PAPAYA-" + uid + "-GRADED",
        "MINT-GRADE-CORE",
        "MINT-GRADE-CODE",
    )
    if action == "verify":
        check_seals("MINT-" + uid + "-GRADED")
    locked = None
    if stage == "check":
        check_seals("MINT-TUNE-GRADED")
        locked = selection(reopen("tune"))
    earlier = prior(stage)
    study = prepare(stage, earlier["limit"])
    print("prepared", stage, len(study.book.cluster), flush=True)
    w, counts, panel, anchor, price = fixed_panel(stage, study, earlier["fixed"])
    prices = {r["tolerance"]: r["upper"] for r in price}
    print("priced", stage, prices, flush=True)
    reference = anchor.sum(0)[:4] / denominators(study.book.limit)[:4]
    data = study.record(locked, reference)
    stem = "mint_" + stage + "_"
    save(RESULTS / (stem + "articles.npz"), data)
    x = reopen(stage)
    if locked is not None:
        check(locked == selection(x) and "totals" not in x)
    rows = scores(stage, x, anchor, prices)
    print("selected", stage, len(selection(x)), flush=True)
    pairs, allocation = compare(stage, study, x, w, counts, panel, anchor)
    for k, item in (
        ("costs", price),
        ("scores", rows),
        ("paired", pairs),
        ("allocation", allocation),
    ):
        name = stem + k
        if action == "export":
            write(name, item)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in item])
        print("verified", stage, action, k, len(item), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

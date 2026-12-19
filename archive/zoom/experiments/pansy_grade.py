"""Reprice all fixed policies and rerun adaptive decisions in 10,000 article draws."""

import sys

import numpy as np

from src import nectarine, pansy
from src.data import RESULTS
from src.guten import check
from src.mango_grade import denominators
from src.mint_grade import selection
from src.pansy_grade import Study, calibration, compare, scores
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import prior
from .mint_grade import fixed_panel, prepare
from .pansy_fit import labeled


def reopen(stage):
    with np.load(RESULTS / ("pansy_" + stage + "_articles.npz")) as f:
        return dict(f)


def run(stage, action):
    check(stage in pansy.STAGES and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "PANSY-PLAN",
        "PANSY-FIT-PLAN",
        "PANSY-RULES-PLAN",
        "PANSY-CORE",
        "PANSY-CALIBRATION",
        "PANSY-OFFERS",
        "PANSY-OPEN-CODE",
        "PANSY-FIT-CODE",
        "PANSY-GRADE-CORE",
        "PANSY-GRADE-CODE",
        "PANSY-TUNE-OPENING",
        "PANSY-CHECK-OPENING",
        "NECTARINE-CORE",
        "NECTARINE-GRADE-CORE",
        "MINT-CORE",
        "MINT-GRADE-CORE",
        "MINT-GRADE-CODE",
        "MINT-" + uid + "-GRADED",
        "GUAVA-CORE",
        "LYCHEE-GRADE-CODE",
    )
    if action == "verify":
        check_seals("PANSY-" + uid + "-GRADED")
    locked = None
    if stage == "check":
        check_seals("PANSY-TUNE-GRADED")
        locked = selection(reopen("tune"))
    earlier = prior(stage)
    before = prepare(stage, earlier["limit"])
    study = Study.make(before, pansy.reopen(stage, "opening")["offers"], nectarine.reopen(stage))
    print("prepared", stage, len(study.book.cluster), flush=True)
    w, counts, panel, anchor, price = fixed_panel(stage, before, earlier["fixed"])
    check(
        table("mint_" + stage + "_costs") == [{k: str(v) for k, v in row.items()} for row in price]
    )
    prices = {r["tolerance"]: r["upper"] for r in price}
    print("priced", stage, prices, flush=True)
    ref = anchor.sum(0)[:4] / denominators(study.book.limit)[:4]
    data = study.record(locked, ref)
    answers = labeled(pansy.reopen(stage, "input"), stage)
    check(np.array_equal(answers[2], study.book.cluster))
    for j in range(3):
        check(np.allclose(answers[0][j], study.streams[j][:, 0, 0], atol=1e-12, rtol=0))
        check(np.array_equal(answers[1], study.streams[j][:, 0, 1]))
    pred = pansy.reopen(stage, "prediction")["pred"]
    calibration_rows, parts = calibration(stage, pred, answers, w)
    data.update(parts)
    stem = "pansy_" + stage + "_"
    path = RESULTS / (stem + "articles.npz")
    check(action == "export" or path.exists())
    save(path, data)
    x = reopen(stage)
    if locked is not None:
        check(locked == selection(x) and "totals" not in x)
    rows = scores(stage, x, anchor, prices)
    print("selected", stage, len(selection(x)), flush=True)
    pairs, allocation = compare(stage, study, x, w, counts, panel, anchor)
    for k, records in (
        ("scores", rows),
        ("calibration", calibration_rows),
        ("paired", pairs),
        ("allocation", allocation),
    ):
        name = stem + k
        if action == "export":
            write(name, records)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in records])
        print("verified", stage, action, k, len(records), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

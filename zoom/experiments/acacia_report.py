"""Replay rates and all paired book comparisons from the public numeric tables."""

import sys

import numpy as np

from src.acacia_pair import contrast, display, forecast_pairs, stats
from src.azalea_compare import weights
from src.guten import check
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_grade import restore


def history(books):
    from .mimosa_grade import restore as mimosa
    from .mimosa_report import earlier

    check_seals("MIMOSA-TEST-GRADED")
    names, data = earlier(books)
    mm = mimosa("test")
    check(np.array_equal(books, mm["books"]))
    names.extend("mimosa." + k for k in mm["names"].tolist())
    old = np.concatenate([data, mm["totals"][..., 0]], axis=1)
    check(old.shape == (60, len(names), 3) and len(names) == 23300)
    check(sum(k.endswith(".unprotected") for k in names) == 5)
    return names, old


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    base = "ACACIA-" + part.upper()
    check_seals(
        "ACACIA-PLAN",
        "ACACIA-DECISION-PLAN",
        "ACACIA-GRADE-CORE",
        "ACACIA-GRADE-CODE",
        "ACACIA-REPORT-CORE",
        "ACACIA-REPORT-CODE",
        base + "-GRADED",
    )
    if act == "verify":
        check_seals(base + "-REPORT")
    if part == "test":
        check_seals("ACACIA-VAL-REPORT")
    d = restore(part)
    past = history(d["books"]) if part == "test" else None
    comparisons, direct = contrast(d, past)
    w = weights(len(d["books"]))
    for label, rows in (
        ("scores", stats(d)),
        ("reliability", forecast_pairs(d, w)),
        ("displays", display(d)),
        ("pairs", comparisons),
        ("ablation", direct),
    ):
        commit("acacia_" + part + "_" + label, rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

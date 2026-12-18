"""Reproduce the price curves and paired uncertainty from the public grades."""

import sys

from src.guten import check
from src.ironwood_pair import table, totals
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_grade import restore
from .acacia_report import history
from .ironwood import load


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    base = "IRONWOOD-" + part.upper()
    check_seals(
        "IRONWOOD-PLAN",
        "IRONWOOD-CORE",
        "IRONWOOD-CODE",
        "IRONWOOD-PAIR-CORE",
        "IRONWOOD-PAIR-CODE",
        "ACACIA-" + part.upper() + "-GRADED",
    )
    if part == "test":
        check_seals("IRONWOOD-VAL-REPORT")
    if act == "verify":
        check_seals(base + "-REPORT")
    a, _, g = load(part)
    past = history(a["books"]) if part == "test" else None
    rates, rows = table(a, g, restore(part), past)
    for k, data in (("totals", totals(a, g)), ("thresholds", rates), ("pairs", rows)):
        commit("ironwood_" + part + "_" + k, data, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Verify the comparison from public book-level numeric outcomes."""

import sys

from src.dogwood_pair import limits, paired, summary
from src.guten import check
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_grade import restore as acacia
from .acacia_report import history
from .dogwood import restore


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    base = "DOGWOOD-" + part.upper()
    check_seals(
        "DOGWOOD-PLAN",
        "DOGWOOD-CORE",
        "DOGWOOD-CODE",
        "DOGWOOD-PAIR-CORE",
        "DOGWOOD-PAIR-CODE",
        "ACACIA-" + part.upper() + "-GRADED",
    )
    if part == "test":
        check_seals("DOGWOOD-VAL-REPORT")
    if act == "verify":
        check_seals(base + "-REPORT")
    p, g = (restore(part, s) for s in ("placed", "graded"))
    prior = history(g["books"]) if part == "test" else None
    for key, values in (
        ("limits", limits(p, g)),
        ("changes", summary(p, g)),
        ("pairs", paired(g, acacia(part), prior)),
    ):
        commit("dogwood_" + part + "_" + key, values, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

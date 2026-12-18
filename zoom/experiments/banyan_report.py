"""Public numerical replay of the unrestricted literal oracle."""

import sys

from src.banyan_pair import compare, describe
from src.guten import check
from src.velocity_store import check_seals

from .acacia_features import commit
from .acacia_grade import restore as prior
from .acacia_report import history
from .banyan import restore


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    base = "BANYAN-" + part.upper()
    check_seals(
        "BANYAN-PLAN",
        "BANYAN-CORE",
        "BANYAN-CODE",
        "BANYAN-PAIR-CORE",
        "BANYAN-PAIR-CODE",
        "ACACIA-" + part.upper() + "-GRADED",
    )
    if part == "test":
        check_seals("BANYAN-VAL-REPORT")
    if act == "verify":
        check_seals(base + "-REPORT")
    y, a, _, g = restore(part)
    past = history(a["books"]) if part == "test" else None
    for k, data in (("totals", describe(y, g)), ("pairs", compare(y, g, prior(part), past))):
        commit("banyan_" + part + "_" + k, data, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

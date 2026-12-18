"""Reprice historical policies on the same 48 article clusters and 1,024 requests."""

import sys

from src.hornbeam import DIRECT, MENU
from src.hornbeam_grade import fit
from src.hornbeam_pair import Panel, comparison
from src.linden_bill import names
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .hornbeam_grade import commit


def prior():
    rows = [dict(**r, arm=r["method"]) for r in receipt("linden_costs") if r["stage"] == "check"]
    articles = []
    for stem in ("pine", "aspen", "poplar", "laurel", "linden"):
        for r in receipt(stem + "_articles"):
            if r.get("stage", "check") != "check":
                continue
            arm = names(
                (
                    stem,
                    r["reader"],
                    r.get("selector", r.get("method")),
                    float(r["rate"]),
                    r.get("mode", "omit"),
                )
            )
            articles.append(dict(**r, arm=arm))
    check(len(rows) == 318 and len(articles) == 48 * 318)
    return rows, articles


def append(rows, articles):
    before, history = prior()
    check(len(rows) == len(MENU) and len(articles) == 48 * len(MENU))
    new = [dict(**r, rights="direct" if r["method"] in DIRECT else "new") for r in rows]
    return Panel.from_rows(before + new, history + articles)


def run(act):
    check_seals(
        "HORNBEAM-GRADE-PLAN",
        "HORNBEAM-GRADE-CORE",
        "HORNBEAM-GRADE-CODE",
        "HORNBEAM-PAIR-CORE",
        "HORNBEAM-PAIR-CODE",
        "HORNBEAM-CHECK-SCORES",
        "HORNBEAM-TUNE-SCORES",
        "LINDEN-WORK",
        "PINE-REPORT",
        "ASPEN-SCORES",
        "LINDEN-SCORES",
        "LAUREL-SCORES",
        "POPLAR-SCORES",
    )
    chosen = fit(receipt("hornbeam_tune_summary"))
    commit("hornbeam_selections", chosen, "verify")
    p = append(receipt("hornbeam_check_summary"), receipt("hornbeam_check_articles"))
    results = list(comparison(p, chosen))
    check(sum(r["primary"] for r in results) == 3)
    commit("hornbeam_pairs", results, act)
    for r in results:
        if r["primary"]:
            print(r["metric"], r["arm"], r["best"], r["delta"], r["low"], r["high"])


if __name__ == "__main__":
    run(*sys.argv[1:])

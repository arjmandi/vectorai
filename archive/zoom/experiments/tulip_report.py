"""Reproduce all reselected comparisons from public whole-book records."""

import sys

import numpy as np

from src.gardenia_display import policy_names as previous_names
from src.petal import check
from src.tulip_display import MENUS, policy_names
from src.tulip_grade import restore, select
from src.tulip_read import inventory, read
from src.tulip_report import contrasts, summaries
from src.velocity_store import check_seals

from .common import write
from .gardenia_report import earlier_archive
from .gardenia_report import restore as previous
from .rooted_data import tab


def archive(books):
    check_seals(
        "GARDENIA-SELECTED",
        "GARDENIA-GRADED",
        "GARDENIA-REPORT-CODE",
        "GARDENIA-RESULTS",
        "GARDENIA-DISPLAY-CODE",
    )
    names, data, elected = earlier_archive(books)
    k = tab("gardenia_choice")[0]["policy"]
    old = previous_names(k)
    ids, last = previous("test", old)
    check(np.array_equal(ids, books))
    elected["gardenia"] = "gardenia." + k
    return names + ["gardenia." + x for x in old], np.concatenate((data, last), axis=1), elected


def check_scores(split, record, names, choice):
    check_seals("TULIP-INPUTS-" + split.upper())
    inputs = inventory(split)
    ids = record["books"]
    check([int(t["book"]) for t in inputs] == list(ids))
    check(list(ids) == [int(r["book"]) for r in read(split + "_bounds")])
    check(record["names"].tolist() == list(names))
    costs = [sum(int(r[tag]) for r in inputs) for tag in ("endpoints", "step16", "step8")]
    check(costs[0] == 480 * len(ids) and costs[0] < costs[1] < costs[2])
    return summaries(split, record, costs, choice["policy"])


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "TULIP-DECISION-PLAN",
        "TULIP-SCOPE-PLAN",
        "TULIP-SELECTED",
        "TULIP-GRADED",
        "TULIP-FORECAST-CODE",
        "TULIP-READ-CODE",
        "TULIP-DISPLAY-CODE",
        "TULIP-GRADE-CODE",
        "TULIP-REPORT-CODE",
        "AZALEA-REPORT-CODE",
        "MAGNOLIA-REPORT-CODE",
    )
    val = restore("val", MENUS)
    choice = select(val["totals"][..., 0].sum(0))
    check(read("choice") == [{k: str(v) for k, v in choice.items()}])
    names = policy_names(choice["policy"])
    test = restore("test", names)
    sv, pv = check_scores("val", val, MENUS, choice)
    st, pt = check_scores("test", test, names, choice)
    earlier, prior, elected = archive(test["books"])
    paired = contrasts(names, test["totals"][..., 0], earlier, prior, choice, elected)
    for tag, rows in (("scores", sv + st), ("certificates", pv + pt), ("paired", paired)):
        if action == "export":
            write("tulip_" + tag, rows)
        for actual, expected in zip(read(tag), rows, strict=True):
            check(actual.keys() == expected.keys())
            for k, v in expected.items():
                if str(v) != actual[k]:
                    check(
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(actual[k]), v, rtol=1e-10, atol=1e-10)
                    )
    print("verified", action, choice["policy"], len(st), len(pt), len(paired), len(earlier))


if __name__ == "__main__":
    main(sys.argv[1])

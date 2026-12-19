"""Public exposure counts, approximation diagnostics, and 10,000 paired book comparisons."""

import sys

import numpy as np

from src.guten import check
from src.mimosa_grade import PARTS, selection
from src.mimosa_pair import describe, differences, panel
from src.mimosa_views import PRIME
from src.sumac_data import table
from src.velocity_store import check_seals

from .mimosa_grade import restore
from .mimosa_reader import commit


def earlier(books):
    from .sycamore_grade import restore as sycamore
    from .sycamore_report import earlier as history

    check_seals("SYCAMORE-TEST-GRADED")
    names, data = history(books)
    sy = sycamore("test")
    check(np.array_equal(books, sy["books"]))
    names.extend("sycamore." + k for k in sy["names"].tolist())
    old = np.concatenate([data, sy["totals"][..., 0]], axis=1)
    check(old.shape == (60, len(names), 3) and len(names) == 22820)
    check(sum(k.endswith(".unprotected") for k in names) == 5)
    return names, old


def run(part, act):
    check(part in PARTS and act in ("export", "replay"))
    check_seals(
        "MIMOSA-VIEWS-PLAN",
        "MIMOSA-GRADE-CORE",
        "MIMOSA-GRADE-CODE",
        "MIMOSA-PAIR-CORE",
        "MIMOSA-PAIR-CODE",
        "MIMOSA-VAL-GRADED",
    )
    if part == "test":
        check_seals("MIMOSA-TEST-GRADED", "MIMOSA-TEST-CHOICE", "MIMOSA-VAL-REPORT")
    if act == "replay":
        check_seals("MIMOSA-" + part.upper() + "-REPORT")
    val = restore("val")
    d = selection(val["totals"][..., 0].sum(0))
    check(table("mimosa_decision") == [{k: str(v) for k, v in d.items()}])
    data = val if part == "val" else restore("test")
    counts, cert = describe(data)
    scores = differences(data)
    prefix = "mimosa_" + part
    commit(prefix + "_summary", counts, act)
    commit(prefix + "_proof", cert, act)
    commit(prefix + "_nested", scores, act)
    row = next(r for r in counts if r["policy"] == PRIME)
    print(part, PRIME, [row[f"hit{k}"] for k in (48, 112, 224)], flush=True)
    if part == "test":
        names, past = earlier(data["books"])
        result = panel(data, names, past, d)
        commit("mimosa_paired", result, act)
        for r in result:
            if r["primary"]:
                print(r["against"], r["level"], r["mine"], r["rival"], r["lo"], r["hi"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

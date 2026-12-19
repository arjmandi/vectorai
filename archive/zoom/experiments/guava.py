"""Check the earlier development queues with a common, recomputed budget per article draw."""

import sys

import numpy as np

from src import mango, papaya, papaya_order, quince
from src.guava_stats import paired, prior_queue
from src.guten import check
from src.mango_replay import REFERENCE, paid
from src.papaya_grade import Study
from src.papaya_stats import selection
from src.quince_stats import matrix
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .papaya_grade import reopen
from .quince_fixed import load, outcomes


def get_book(stage, limit):
    d = mango.reopen(stage)
    raw, _ = paid(stage, d)
    scores, group, cluster = outcomes(stage, d, quince.reopen(stage), raw)
    return Study.load(
        d, papaya.reopen(stage), papaya_order.reopen(stage), scores, group, cluster, limit
    )


def panel(stage, data):
    old, counts = load(stage)
    check(np.array_equal(counts, data["limit"]))
    fixed = np.concatenate([old, data["fixed"]])
    del old
    check(len(fixed) == 54516)
    anchor = fixed[REFERENCE].copy()
    return (*matrix(counts, fixed), anchor)


def prior(stage):
    tag = stage.upper()
    check_seals(
        "GUAVA-PLAN",
        "GUAVA-CORE",
        "GUAVA-CODE",
        "PAPAYA-GRADE-CODE",
        "PAPAYA-ORDER-CODE",
        "PAPAYA-CORE",
        "PAPAYA-" + tag + "-GRADED",
        "PAPAYA-" + tag + "-PATHS",
        "PAPAYA-" + tag + "-ORDERS",
        "QUINCE-" + tag + "-FIXED",
        "QUINCE-FIXED-CODE",
        "MANGO-GRADE-CODE",
    )
    return reopen(stage)


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    base = prior(stage)
    if action == "verify":
        check_seals("GUAVA-" + stage.upper() + "-GRADED")
    book = get_book(stage, base["limit"])
    w, counts, panel_f1, anchor = panel(stage, base)
    print("prepared", stage, len(book.cluster), len(w), flush=True)
    old = {(r["role"], r["against"], r["metric"]): r for r in table("papaya_" + stage + "_paired")}
    out, changes = [], []
    choices = selection(base)
    check(len(choices) == 43)
    for (role, idx), prev in zip(choices.items(), base["values"], strict=True):
        pair, rows = prior_queue(book, idx, w, counts, prev)
        changes.extend(dict(stage=stage, role=role, index=idx, **row) for row in rows)
        for row in paired(stage, role, idx, w, counts, panel_f1, anchor, *pair):
            other = old[role, row["against"], row["metric"]]
            for k, v in row.items():
                if k not in ("lo", "hi") and str(v) != other[k]:
                    check(abs(float(v) - float(other[k])) < 1e-8)
            row.update(conditional_lo=other["lo"], conditional_hi=other["hi"])
            out.append(row)
        print(stage, role, idx, len(out), flush=True)
    for key, body in (("paired", out), ("allocation", changes)):
        stem = "guava_" + stage + "_" + key
        if action == "export":
            write(stem, body)
        check(table(stem) == [{k: str(v) for k, v in row.items()} for row in body])
        print("verified", stage, action, key, len(body), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

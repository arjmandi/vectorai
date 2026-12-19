"""Reproduce the upper bounds and paired contrasts without any private question data."""

import sys

import numpy as np

from src.data import RESULTS
from src.grid_limit_score import effects, summaries, tally, validate
from src.response_audit import check
from src.velocity_store import check_seals

from .response_io import emit, rows
from .response_report import saved


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "GRID-LIMIT-PLAN",
        "GRID-LIMIT-BOUND-PLAN",
        "GRID-LIMIT-CODE",
        "GRID-LIMIT-TABLES",
        "GRID-LIMIT-TABLES-AGAIN",
        "GRID-LIMIT-READ-CODE",
        "GRID-LIMIT-READ",
        "GRID-LIMIT-VERIFIED",
        "GRID-LIMIT-GRADE-CODE",
        "GRID-LIMIT-PANEL",
        "RESPONSE-GRADED",
        "RESPONSE-READ-CODE",
        "RESPONSE-AUDIT-CORE",
        "RESPONSE-REPORT",
    )
    if act != "export":
        check_seals("GRID-LIMIT-RESULTS")
    with np.load(RESULTS / "response_grid_panel.npz", allow_pickle=False) as z:
        a = dict(z)
    print(act, validate(a, saved("rank")), "prior choices matched")
    records = rows("response_grid_checks")
    count = a["count"]
    check(sum(int(r["total"]) for r in records) == int(count.sum()))
    check(sum(int(r["fixed_set"]) for r in records) == int((count == 3).sum()))
    check(min(float(r["lower_slack"]) for r in records) >= 0)
    for k, data in (("tally", tally(a)), ("menu", summaries(a)), ("effects", effects(a))):
        out = list(data)
        emit("grid_" + k, out, act)
        print(act, k, len(out), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

"""Replay adaptive decisions and compare with optimal fixed mixtures at equal work."""

import sys
from collections import defaultdict

import numpy as np

from src.pair_fallback import GROUPS, PANEL, PLAN, check_plan
from src.pair_fallback_report import report
from src.pair_release import FILE, emit, require
from src.velocity_store import check_seals


def run(act):
    require(act in ("export", "verify", "replay"))
    check_seals(
        "PAIR-RELEASE-SOURCE-CODE",
        "PAIR-RELEASE-GRADE",
        "PAIR-RELEASE-REPORT-CODE",
        "PAIR-FALLBACK-PLAN",
        "PAIR-FALLBACK-READ",
        "PAIR-FALLBACK-READ-CODE",
        "PAIR-FALLBACK-GRADE",
        "PAIR-FALLBACK-GRADE-CODE",
        "PAIR-FALLBACK-REPORT-CODE",
    )
    if act != "export":
        check_seals("PAIR-FALLBACK-REPORT")
    data = []
    for path in (PLAN, FILE, PANEL):
        with np.load(path, allow_pickle=False) as archive:
            data.append(dict(archive))
    d, a, y = data
    check_plan(d)
    require(set(y) == set(GROUPS))
    tables = defaultdict(list)
    for group in GROUPS:
        for k, rows in report(group, d, a, y[group]).items():
            tables[k].extend(rows)
        print(act, group, "complete", flush=True)
    for k, rows in tables.items():
        emit("swap_" + k, rows, act)
        print(act, k, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

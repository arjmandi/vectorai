"""Replay the numerical attribution without opening source papers or generated prose."""

import sys

import numpy as np

from src.paper_trace import FIL, PANEL, check_panel, check_picks, emit, need
from src.paper_trace_report import between, changes, summaries
from src.velocity_store import check_seals


def run(act):
    need(act in ("export", "verify", "replay"))
    check_seals(
        "PAPER-TRACE-PLAN",
        "PAPER-TRACE-READ-CODE",
        "PAPER-TRACE-READ",
        "PAPER-TRACE-GRADE-CODE",
        "PAPER-TRACE-GRADE",
        "PAPER-TRACE-REPORT-CODE",
        "PAPER-TRACE-PRIOR",
    )
    if act != "export":
        check_seals("PAPER-TRACE-REPORT")
    with np.load(FIL, allow_pickle=False) as inp, np.load(PANEL, allow_pickle=False) as scored:
        a, b = dict(inp), dict(scored)
    check_panel(a, b)
    print(act, len(b["item"]), "papers", check_picks(a), "dense disagreement")
    reports = summaries(b)
    reports["movement"] = list(changes(a, b))
    reports["contrast"] = list(between(b))
    for k, data in reports.items():
        emit(k, data, act)
        print(k, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

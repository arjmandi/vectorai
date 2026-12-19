"""Paired numerical replay without private data or a sentence encoder."""

import sys

from src.paper_meaning import read, report
from src.paper_trace import emit, need
from src.velocity_store import check_seals


def run(action):
    need(action in ("export", "verify", "replay"))
    check_seals(
        "PAPER-TRACE-GRADE",
        "PAPER-TRACE-READ-CODE",
        "PAPER-TRACE-REPORT-CODE",
        "PAPER-MEANING-PLAN",
        "PAPER-MEANING-CODE",
        "PAPER-MEANING-BASE",
        "PAPER-MEANING-AGAIN",
    )
    if action != "export":
        check_seals("PAPER-MEANING-REPORT")
    scores, high, checks = read()
    emit("similarity_validation", checks, action)
    for k, out in report(scores, high).items():
        emit("similarity_" + k, out, action)
        print(action, k, len(out), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

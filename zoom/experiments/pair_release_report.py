"""Replay paired comparisons over published numerical records, with no text or inference."""

import sys

import numpy as np

from src.pair_release import FILE, emit, require
from src.pair_release_report import (
    accuracy,
    clocks,
    envelope,
    figures,
    frontiers,
    panels,
    rosters,
    stages,
    timing,
    title_scores,
    twowiki,
)
from src.velocity_store import check_seals


def run(act):
    require(act in ("export", "verify", "replay"))
    check_seals(
        "PAIR-RELEASE-PLAN",
        "PAIR-RELEASE-SOURCE-CODE",
        "PAIR-RELEASE-SOURCES",
        "PAIR-RELEASE-GRADE-CODE",
        "PAIR-RELEASE-GRADE",
        "PAIR-RELEASE-REPORT-CODE",
    )
    if act != "export":
        check_seals("PAIR-RELEASE-REPORT")
    with np.load(FILE, allow_pickle=False) as f:
        a = dict(f)
    profiles = timing(a)
    ratios, freq = envelope(profiles)
    for k, output in [
        ("roster", rosters(a)),
        ("authors", title_scores(a)),
        ("figures", figures()),
        ("accuracy", accuracy(a)),
        ("comparisons", list(panels(a)) + twowiki()),
        ("frontier", frontiers(a)),
        ("stages", stages(a)),
        ("clocks", clocks(profiles)),
        ("envelope", ratios),
        ("eligibility", freq),
    ]:
        rows = list(output)
        emit(k, rows, act)
        print(act, k, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

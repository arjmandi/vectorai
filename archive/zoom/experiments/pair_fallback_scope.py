"""Trace every previously chosen threshold under the stronger final decision."""

import sys

import numpy as np

from src.pair_fallback import GROUPS, PANEL, PLAN, check_plan
from src.pair_fallback_report import ARMS
from src.pair_fallback_scope import data, sample, simultaneous
from src.pair_release import FILE, emit, read, require
from src.velocity_store import check_seals


def audit(rows, diagnostics, limits):
    base = {(r["group"], r["rule"], r["final"]): r for r in read("pair_release_swap_panels")}
    require(len(base) == len(rows))
    for r in rows:
        other = base[r["group"], r["rule"], r["final"]]
        for x, y in [
            ("active", "nontrivial"),
            ("small", "bought"),
            ("delegated", "delegated"),
            ("lost_exact", "losses"),
            ("correct", "correct"),
            ("hard_correct", "offlist_correct"),
        ]:
            require(int(r[x]) == int(other[y]))

    def entry(x):
        return x["group"], x["final"], x["rule"], float(x["tolerance_pp"]), int(x["protect"])

    table = {entry(r): r for r in read("pair_release_swap_thresholds")}
    f = {(r["group"], r["final"], r["tolerance_pp"], r["protect"]): r["work"] for r in limits}
    for r in diagnostics:
        require(
            abs(r["floor"] - f[r["group"], r["final"], r["tolerance_pp"], r["protect"]]) < 1e-10
        )
        if r["rule"] in ARMS:
            o = table[entry(r)]
            for k in ("passes", "twice_draws", "joint_draws"):
                require(int(o[k]) == int(r[k]), k)
            require(int(o["quality_draws"]) == r["qualify_draws"])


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
        "PAIR-FALLBACK-REPORT",
        "PAIR-FALLBACK-REPORT-CODE",
        "PAIR-FALLBACK-SCOPE-PLAN",
        "PAIR-FALLBACK-SCOPE-CODE",
    )
    if act != "export":
        check_seals("PAIR-FALLBACK-SCOPE")
    items = []
    for path in (PLAN, FILE, PANEL):
        with np.load(path, allow_pickle=False) as archive:
            items.append(dict(archive))
    d, a, y = items
    check_plan(d)
    terms, limits, panels, intervals, totals = [], [], [], [], []
    for k in GROUPS:
        bill, check, rows, internal = data(k, d, a, y[k])
        print(act, k, "point checks", len(rows), flush=True)
        angles, results = simultaneous(k, sample(k, a[k + "_cluster"], y[k], internal))
        terms.append(bill)
        limits.extend(check)
        panels.extend(rows)
        intervals.extend(angles)
        totals.extend(results)
    audit(panels, totals, limits)
    for k, rows in [
        ("terms", terms),
        ("limits", limits),
        ("scope", panels),
        ("bands", intervals),
        ("joint", totals),
    ]:
        emit("swap_" + k, rows, act)
        print(act, k, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

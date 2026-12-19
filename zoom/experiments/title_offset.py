"""Replay all 154 title score tables, including the unreachable oracle correction."""

import sys
from fractions import Fraction

import numpy as np

from src.title_offset import PAIRS, check, decisions, integer_table, perturbation, solve
from src.velocity_store import check_seals

from .matching_grade import emit, rows, setup
from .title_pair import SELECT, raw_tables


def verify_witness(raw, lengths, owner, units, result, rule):
    # Fresh rational arithmetic. Never use branch-and-bound masks to credit the winner.
    offset = [Fraction(x, units) for x in result["offsets"]]
    hits, ties = 0, 0
    by = [0, 0, 0, 0]
    for row, n, a in zip(raw, lengths, owner, strict=True):
        scores = [Fraction(float(v)) / int(n) + u for v, u in zip(row, offset, strict=True)]
        best = max(scores)
        ok = scores[a] == best if rule == "favor" else scores.index(best) == a
        ties += int(scores.count(best) > 1)
        by[a] += int(ok)
        hits += int(ok)
    check(hits == sum(by) == result["correct"])
    return dict(correct=hits, ties=ties, **{f"right_{i}": n for i, n in enumerate(by)})


def exact(raw, lengths, owner, row, name, scale, check_epsilon=False):
    units, data = integer_table(raw, owner, lengths)
    initial = decisions(data, owner, [0] * 4, "first")
    bound = int(row["offset_bound"])
    check(initial == int(row["first"]))
    output, check_eps = [], []
    for rule in ("first", "favor"):
        result = solve(data, owner, rule)
        receipt = verify_witness(raw, lengths, owner, units, result, rule)
        check(initial <= receipt["correct"] <= bound)
        output.append(
            dict(
                record=name,
                strength=scale,
                rule=rule,
                questions=len(owner),
                first=initial,
                pair_bound=bound,
                **receipt,
                units=units,
                **{f"offset_{i}": a for i, a in enumerate(result["offsets"])},
                nodes=result["nodes"],
                leaves=result["leaves"],
            )
        )
    check(output[0]["correct"] <= output[1]["correct"])
    if check_epsilon:
        result = perturbation(data, owner, 360)
        check(result["floor"] == bound and result["below"] < 360 <= result["at"])
        s = raw / lengths[:, None]
        margins = np.array([s[:, i] - s[:, j] for i, j in PAIRS])
        scale0 = float(np.median(np.abs(margins - np.median(margins, axis=1)[:, None])))
        check_eps.append(
            dict(
                record=name,
                strength=scale,
                **result,
                denominator=4 * units,
                min_uniform=result["four_epsilon"] / (4 * units),
                centered_median_abs=scale0,
            )
        )
    return output, check_eps


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "RAYS-RESULTS",
        "MATCHING-READY",
        "MATCHING-READ",
        "MATCHING-ANALYSIS",
        "MATCHING-RESULTS",
        "TITLE-PAIR-CODE",
        "TITLE-PAIR-RESULTS",
        "TITLE-OFFSET-PLAN",
        "TITLE-OFFSET-CODE",
    )
    if act != "export":
        check_seals("TITLE-OFFSET-RESULTS")
    panel, pools, controls = setup()
    results = {(r["record"], r["strength"]): r for r in rows("matching_title_totals")}
    witnesses, errors = [], []
    for name, strength, raw, lengths in raw_tables(panel, controls):
        row = results.pop((name, str(strength)))
        both, eps = exact(raw, lengths, panel.owner, row, name, strength, name == "original")
        witnesses.extend(both)
        errors.extend(eps)
        if name in SELECT or name == "centroid":
            print(
                name,
                strength,
                both[0]["first"],
                both[0]["correct"],
                both[1]["correct"],
                both[1]["pair_bound"],
                flush=True,
            )
    check(not results and len(witnesses) == 308 and len(errors) == 2)
    for k, data in (("title_exact", witnesses), ("title_perturb", errors)):
        emit(k, data, act)
        print(k, act, len(data), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

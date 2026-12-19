"""Exact price of question-independent mixtures from 27 grade totals."""

import json
import sys
from pathlib import Path

from .channel import pack_policy, unpack_policy
from .menu_bound import SCALE, Problem, check, require

DEFAULT = Path(__file__).resolve().parents[1] / "output/beacon-fixed.json"


def problem(report):
    denom = report["denom"]
    names = report["names"]
    require(report["version"] == 1 and report["unit"] == SCALE, "Wrong scale")
    require(
        len(denom) == 4
        and all(type(v) is int and 0 < v <= denom[0] for v in denom)
        and denom[1] == denom[0],
        "Bad denominators",
    )
    rows = report["entries"]
    require(len(rows) == len(names) == len(set(names)) == 27, "Missing fixed readers")
    for j in range(9):
        pool = []
        for key in ("retrieval", "locator", "learned"):
            row = rows[names.index(key + "_" + str(j))]
            require(
                len(row) == 5
                and all(type(x) is int for x in row)
                and row[0] == j * denom[0] * SCALE
                and all(abs(x) <= d * SCALE for x, d in zip(row[1:], denom, strict=True)),
                "Wrong work or grade",
            )
            pool.append(row)
        if j in (0, 8):
            require(all(r == pool[0] for r in pool), "Inconsistent common endpoints")
        if j == 8:
            require(not any(pool[0][1:]), "Wrong exhaustive grade")
    return Problem([rows], tuple(v * SCALE // 100 for v in denom))


def verify(report):
    p = problem(report)
    weights, prices = unpack_policy(report)
    proof = check(p, weights, prices)
    require(proof.exact, "Unequal costs")
    (weights,) = weights
    return dict(
        reads=float(proof.high / (report["denom"][0] * SCALE)),
        active=len(weights),
        **{
            k: float(-x / (SCALE * d))
            for k, x, d in zip(
                ("f1", "source", "late", "hard"), proof.losses, report["denom"], strict=True
            )
        },
    ), [dict(name=report["names"][j], share=float(v)) for j, v in sorted(weights.items())]


def search(denom, names, entries):
    from .channel_polish import optimize
    from .menu_search import solve

    record = dict(version=1, unit=SCALE, denom=denom, names=names, entries=entries)
    p = problem(record)
    verdict, act, prices = solve(p, names.index("retrieval_8"))
    if not verdict.exact:
        verdict, act, prices, _ = optimize(p, act)
    record.update(pack_policy(act, prices))
    verify(record)
    return record


def main(file=DEFAULT):
    result, weights = verify(json.loads(Path(file).read_text()))
    print("verified exact optimum", result)
    for row in weights:
        print(row["name"], row["share"])


if __name__ == "__main__":
    main(*sys.argv[1:])

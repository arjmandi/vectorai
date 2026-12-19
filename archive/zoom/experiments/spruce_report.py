"""Reproduce the paired host comparison from the published ledger alone."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_report import band
from .guten_data import catalog
from .reader_replay import records
from .spruce_host import COSTS, REPEATS, WORK, expected

SEED = 201241
NAME = "spruce_host"
COUNT = 10000


def collect(cost, audit, spine, receipt):
    ids = [m["book"] for m in spine]
    n = len(ids)
    check([m["book"] for m in audit] == ids)
    check(n > 0 and len(set(ids)) == n and len(cost) == n * 2 * REPEATS)
    lookup = {(r["book"], int(r["repeat"]), int(r["fast"])): r for r in cost}
    check(len(lookup) == len(cost))
    table = np.zeros((n, 2, REPEATS, len(COSTS)))
    totals = dict(books=n, questions=30 * n, deliveries=n * 2 * REPEATS)
    for k in ("pairs", "tokens", "reply", "syntax", "solves", "calls"):
        totals[k] = 0
    for k in set(audit[0]) - {"book"}:
        totals[k] = sum(int(r[k]) for r in audit)
    totals["phrase_rows"] = totals["syntax_rows"] + totals["reply_rows"]
    totals["inputs"] = sum(totals[k + "_inputs"] for k in ("syntax", "reply", "location"))
    for j, key in enumerate(ids):
        a = lookup[key, 0, 0]
        row = {k: int(v) for k, v in audit[j].items() if k != "book"}
        check(len(bytes.fromhex(a["output"])) == 32)
        check(
            int(a["rounds"]) == receipt["rounds"][j].max()
            and int(a["pairs"]) == receipt["count"][j].sum()
            and int(a["tokens"]) == receipt["tokens"][j].sum()
        )
        # Forty arrays over 32 regions, twenty top passage indices, and one full score vector.
        check(row["plan_values"] == 30 * (40 * 32 + 20 + int(spine[j]["passages"])))
        check(row["initial"] == 960 and row["read"] == int(a["pairs"]))
        check(row["location_inputs"] == row["initial"] * 56 + row["read"] * 103)
        check(
            row["syntax_inputs"] == row["syntax_rows"] * 34
            and row["reply_inputs"] == row["reply_rows"] * 46
        )
        check(
            row["predictions"]
            == 2 * (row["initial"] + row["read"]) + row["syntax_rows"] + row["reply_rows"]
        )
        for k in ("pairs", "tokens", "reply", "syntax", "solves", "calls"):
            totals[k] += int(a[k])
        for f in (0, 1):
            for rep in range(REPEATS):
                r = lookup[key, rep, f]
                check(int(r["slot"]) == (j + rep + f) % 2 and all(r[k] == a[k] for k in WORK))
                v = table[j, f, rep]
                v[:] = [float(r[k]) for k in COSTS]
                check(
                    (v >= 0).all()
                    and np.isfinite(v).all()
                    and v[0] > 0
                    and abs(v[1:].sum() - v[0]) < 1e-8
                )
    return table, totals


def rates(table, draws):
    check(table.shape == (draws.shape[1], 2, REPEATS, len(COSTS)))
    chosen = np.argsort(table[:, :, :, 0], axis=2, kind="stable")[:, :, REPEATS // 2]
    selected = np.take_along_axis(table, chosen[:, :, None, None], axis=2)[:, :, 0]
    result = []
    for tag, x in (("median", selected), ("mean", table.mean(2))):
        for v, k in enumerate(COSTS):
            z = x[:, :, v]
            t = draws @ z
            check((t[:, 1] > 0).all())
            result.append(
                dict(
                    statistic=tag,
                    part=k,
                    original=t[0, 0],
                    compiled=t[0, 1],
                    saved=t[0, 0] - t[0, 1],
                    improved=int((z[:, 1] < z[:, 0]).sum()),
                    **band("ratio", t[:, 0] / t[:, 1]),
                )
            )
    return result


def main(verify):
    check_seals(
        "SPRUCE-PLAN",
        "SPRUCE-CORE",
        "SPRUCE-HOST-CODE",
        "SPRUCE-HOST-PILOT",
        "SPRUCE-HOST",
        "SPRUCE-REPORT-CODE",
        "POOL-GRADE-CODE",
        "POOL-SELECT-CODE",
        "GUTEN-DATA",
    )
    if verify:
        check_seals("SPRUCE-HOST-REPORT")
    tests = records(NAME + "_tests")
    check(tests == records(NAME + "_pilot_tests") and len(tests) == 6)
    table, totals = collect(records(NAME), records(NAME + "_audit"), catalog("test"), expected())
    for k in ("tests", "trees", "rows", "nodes", "bytes"):
        totals["forest_" + k] = sum(int(r[k]) for r in tests)
    totals["compile"] = float(records(NAME + "_start")[0]["compile"])
    out = rates(table, price_draws(SEED, COUNT, len(table)))
    for k, data in (("comparison", out), ("totals", [{k: totals[k] for k in sorted(totals)}])):
        name = NAME + "_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, data)
        check(records(name) == [{a: str(b) for a, b in r.items()} for r in data])
        print("verified", name, len(data), data[0])


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")

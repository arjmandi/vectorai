"""Fast checks of path counts, precision targets and the public terminal decisions."""

from itertools import permutations

import numpy as np

from src.native import extension
from src.strata import plan
from src.velocity_store import check_seals

from .reader_replay import records
from .stride_full import ALLOWANCE, CAP, EPS, NAMES, SIZES, digest, direct, probes
from .stride_local import E, N, sites
from .stride_optimal import down, up


def check(ok):
    if not ok:
        raise ValueError("Inconsistent numerical archive")


def verify_cardinality(row, pos, mode, eps, i):
    p = plan(N, mode, pos, eps)
    check(
        int(row["n"]) == N
        and float(row["tol"]) == eps
        and int(row["position"]) == pos
        and row["path"] == NAMES[mode]
        and int(row["index"]) == i
        and tuple(
            int(row[x]) for x in ("left", "right", "count", "one_less_left", "one_less_right")
        )
        == (p.left, p.right, p.count, p.fail_left, p.fail_right)
    )
    check(
        float(row["achieved_mass"])
        == up(p.upper)
        <= eps
        < down(p.lower)
        == float(row["one_less_mass"])
    )
    check(
        int(row["binary_pass"]) == int(row["rational_pass"]) == 1
        and float(row["achieved_mass"]) <= float(row["rational"]) <= float(row["error"]) <= eps
        and abs(float(row["value"])) <= 1
    )
    r = int(row["prior_radius"])
    check(
        p.count <= int(row["prior_distinct"]) == sites(pos, r)
        and int(row["prior_visits"]) == 2 * r + 1
    )


def windows():
    data = iter(records("stride_windows"))
    reports = iter(records("stride_optimal"))
    ix = probes(E, 64)
    for mode in (2, 3):
        for eps in EPS:
            report = next(reports)
            check(
                report["path"] == NAMES[mode]
                and float(report["tol"]) == eps
                and report["positions"] == digest(ix)
                and int(report["binary"]) == len(ix)
            )
            rows = [next(data) for _ in ix]
            for i, (r, j) in enumerate(zip(rows, ix, strict=True)):
                verify_cardinality(r, int(j), mode, eps, i)
            check(float(report["mean"]) == np.mean([int(v["count"]) for v in rows]))
            center = next(v for v in rows if int(v["position"]) == N // 2)
            check(report["center"] == center["count"])
    check(not list(data) and not list(reports))
    return len(ix) * len(EPS) * 2


def traversals():
    full = iter(records("stride_full"))
    local = iter(records("stride_checks"))
    op = extension("stride")
    loops = 0
    for e in SIZES:
        n, s = 2**e + 1, 2 ** (e // 2)
        ix = probes(e)
        for mode in [0, 1] if e <= 30 else [0]:
            record = next(full)
            loops += 1
            keep = 1 + (n + s - 2) // s
            check(
                record["path"] == NAMES[mode]
                and int(record["n"]) == int(record["recovered"]) == n
                and int(record["s"]) == s
            )
            check(
                int(record["retained"]) == keep
                and int(record["bytes"]) == 8 * (4 * keep + 5 * (s + 1) + len(ix))
                and int(record["requests"]) == len(ix)
                and record["positions"] == digest(ix)
            )
            check(
                0 <= float(record["endpoint"]) <= float(record["bound"]) < 1e-8
                and float(record["maximum"]) <= 1
            )
            check(
                float(record["all_error"]) == up(float(record["bound"]) + ALLOWANCE)
                and float(record["seconds"])
                == sum(float(record[v]) for v in ("block", "solve", "check"))
            )
            if e <= 20:
                sample = op.whole(n, mode, s, ix)["sample"]
                check(digest(sample) == record["answer"])
                check(abs(sample - direct(n, mode, ix)).max() == float(record["direct_gap"]))
            a = op.generated(n, mode, ix, EPS, CAP, False)
            check(digest(a) == record["proof"])
            for i, tol in enumerate(EPS):
                r = next(local)
                check(
                    int(r["n"]) == n
                    and r["path"] == record["path"]
                    and float(r["tol"]) == tol
                    and r["positions"] == record["positions"]
                )
                check(
                    float(r["width"]) == a[:, i, 3].max() and float(r["sites"]) == a[:, i, 4].mean()
                )
                check(
                    int(r["failures"]) == int((a[:, i, 6] == 0).sum())
                    and int(r["unexplained"]) == 0
                )
    check(not list(full) and not list(local))
    return loops


def accounting():
    x = records("stride_local")
    check(len(x) == 16)
    for row in x:
        n = int(row["requests"])
        pos = probes(E, n)
        check(len(pos) == n and digest(pos) == row["positions"] and int(row["n"]) == N)
        if int(row["failures"]) == n:
            check(not row["fixed_ratio"])
        else:
            distinct = sites(pos, int(row["fixed_radius"])).mean()
            check(
                float(row["fixed_mean"]) == distinct
                and float(row["fixed_ratio"]) == distinct / float(row["mean"])
            )
        if row["listed"]:
            check(float(row["listed_mean"]) == sites(pos, int(row["listed"])).mean())
    runs = records("stride_clock")
    check(len(runs) == 18)
    seen = {}
    for i, order in enumerate(permutations(("blocks", "28", "32"))):
        for j, method in enumerate(order):
            row = runs[3 * i + j]
            check(int(row["cycle"]) == i and int(row["slot"]) == j and row["method"] == method)
            check(
                seen.setdefault(method, row["digest"]) == row["digest"]
                and float(row["total"]) == float(row["planning"]) + float(row["reading"])
                and float(row["cold"]) == float(row["total"]) + float(row["setup"])
            )
    return len(runs)


if __name__ == "__main__":
    check_seals(
        *(
            f"STRIDE-{part}"
            for part in (
                "PLAN",
                "TEST",
                "KERNEL",
                "FULL",
                "GREEN",
                "LOCAL",
                "OPTIMAL-PLAN",
                "OPTIMAL-CODE",
                "OPTIMAL",
                "BLOCKS-PLAN",
                "BLOCKS-CODE",
                "BLOCKS",
                "AUDIT",
            )
        )
    )
    print("minimum counts", windows(), flush=True)
    print("timed batches", accounting(), flush=True)
    print("traversal rows", traversals(), flush=True)

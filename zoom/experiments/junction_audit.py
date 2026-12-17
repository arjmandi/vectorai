"""Read the numerical stopping records and check every reported sample and resolution."""

import sys
from collections import defaultdict

from src.beacon import require
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .reader_replay import compare, records

LEVELS = (1, 2, 4, 8, 16, 32)
GROUPS = {p: (p,) for p in PANELS}
GROUPS["all"] = tuple(PANELS)
TYPES = ("uniform", "local")


def table(name, keys):
    obj = {}
    for row in records("junction_" + name):
        key = tuple(row[x] if x in ("panel", "method") else int(row[x]) for x in keys)
        require(key not in obj, "Duplicate numerical record")
        obj[key] = {k: float(v) for k, v in row.items() if k not in keys}
    return obj


def check(base, first, bounds):
    require(
        set(base) == {(p, i) for p in PANELS for i in range(16)}
        and set(first) == {(*ix, m) for ix in base for m in TYPES}
        and set(bounds) == {(*ix, m, j) for ix in base for m in TYPES for j in LEVELS},
        "Unexpected batch inventory",
    )
    for ix, r in base.items():
        n = r["n"]
        require(
            n == 32
            and 0 <= r["bound_rate"] < 1
            and 0 < r["min_local"] <= r["mean_local"] <= 1 + 1e-12
            and 0 <= r["batch_changes"] <= n
            and 0 <= r["precision_changes"] <= n,
            "Bad local weights or conversion count",
        )
        for m in TYPES:
            f = first[*ix, m]
            dist = {j: f["at_" + str(j)] for j in (0, *LEVELS)}
            require(
                n == f["n"] == sum(dist.values())
                and all(v >= 0 and int(v) == v for v in dist.values())
                and sum((j or LEVELS[-1]) * v for j, v in dist.items()) == f["total"],
                "Unexpected first certificate",
            )
            previous = 0
            elapsed = 0
            for j in LEVELS:
                a = bounds[*ix, m, j]
                b = bounds[*ix, "local", j]
                require(
                    a["n"] == n
                    and 0 <= a["stable_wrong"] <= a["stable"] <= n
                    and a["stable_wrong"] + a["agreed"] <= n
                    and a["failed"] == 0
                    and 0 <= dist[j] <= a["certified"] <= a["agreed"] <= n
                    and a["certified"] <= a["cumulative"] == previous + dist[j] <= n
                    and a["gap_state"] <= 1e-10
                    and a["gap_output"] <= 0
                    and a["actual"] <= a["predicted"] + 1e-10
                    and a["update"] >= elapsed
                    and a["certified"] <= b["certified"]
                    and a["cumulative"] <= b["cumulative"]
                    and b["predicted"] <= a["predicted"] + 1e-10
                    and all(
                        a[k] == b[k]
                        for k in ("actual", "agreed", "stable", "stable_wrong", "update")
                    ),
                    "A bound, agreement or stopping count is inconsistent",
                )
                previous = a["cumulative"]
                elapsed = a["update"]


def summarize(base, first, bounds):
    check(base, first, bounds)
    tables = defaultdict(list)
    for name, panels in GROUPS.items():
        ids = [k for k in base if k[0] in panels]
        n = int(sum(base[k]["n"] for k in ids))
        require(n == 512 * len(panels), "Wrong sample")
        stats = dict(panel=name, n=n)
        for t in (
            "tokens",
            "precision_changes",
            "batch_changes",
            "construction",
            "solve",
            "readout",
            "prep",
            "barrier",
        ):
            stats[t] = sum(base[k][t] for k in ids)
        stats["bound_rate"] = max(base[k]["bound_rate"] for k in ids)
        stats["min_local"] = min(base[k]["min_local"] for k in ids)
        tables["numerical"].append(stats)
        for m in TYPES:
            total = sum(first[*k, m]["total"] for k in ids)
            done = sum(first[*k, m]["at_0"] for k in ids)
            tables["stopping"].append(
                dict(
                    panel=name,
                    method=m,
                    n=n,
                    total=total,
                    mean=total / n,
                    unproved=done,
                    **{f"at_{j}": sum(first[*k, m][f"at_{j}"] for k in ids) for j in LEVELS},
                )
            )
            inspection = 0.0
            for j in LEVELS:
                t = [bounds[*k, m, j] for k in ids]
                r = dict(panel=name, method=m, exchanges=j, n=n)
                for key in (
                    "agreed",
                    "stable",
                    "stable_wrong",
                    "certified",
                    "cumulative",
                    "failed",
                    "update",
                    "readout",
                    "residual",
                    "propagate",
                    "compare",
                ):
                    r[key] = sum(x[key] for x in t)
                for key in ("actual", "predicted", "output", "gap_state", "gap_output"):
                    r[key] = max(x[key] for x in t)
                inspection += r["readout"] + r["residual"] + r["propagate"] + r["compare"]
                r["checks_so_far"] = inspection
                tables["levels"].append(r)
    return dict(tables)


def main(export):
    check_seals("JUNCTION-READ", "JUNCTION-READ-PLAN", "JUNCTION-BOUND-CODE")
    tables = summarize(
        table("batches", ("panel", "batch")),
        table("first", ("panel", "batch", "method")),
        table("bounds", ("panel", "batch", "method", "exchanges")),
    )
    for name, items in tables.items():
        if export:
            write("junction_" + name, items)
        compare(records("junction_" + name), items)
        print("checked", name, len(items))


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    main(len(sys.argv) == 1)

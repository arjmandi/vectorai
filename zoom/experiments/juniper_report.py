"""Reproduce the effort comparison from aggregate numerical observations."""

import csv
import sys

import numpy as np

from src.data import RESULTS
from src.juniper import CONTROLS, demand
from src.velocity_store import check_seals

from .common import write
from .hickory_design import STEPS
from .juniper_run import SIZES

DEEP = (256, 512, 1024, 2048)
MENUS = {"fit": 1263, "valid": 384}
NAMES = ("relative", "rank", "gain", "accepted", "invalid", "discrepancy", "elapsed", "wall")


def records(label):
    with (RESULTS / f"{label}.csv").open() as f:
        yield from csv.DictReader(f)


def raw():
    data = {}
    for src, ref in (("scale", "scale"), ("menus", "design")):
        old = list(records("hickory_" + ref))
        for r in records("juniper_" + src):
            part, j, key, k = r["part"], int(r["index"]), r["method"], int(r["iteration"])
            n = MENUS.get(part, len(SIZES))
            row = tuple(float(r[m]) for m in NAMES)
            a, b, c, d, e, t, g, h = row
            demand(
                0 <= j < n
                and (part == "synthetic") == (src == "scale")
                and key in CONTROLS
                and k in STEPS
                and np.isfinite(row).all()
                and b >= 1
                and a >= 1 - 1e-8
                and c >= -k * 1e-10 - 1e-12
                and d == int(d)
                and e == int(e)
                and 0 <= d <= d + e <= k
                and 0 <= t <= 1e-10 + 1e-12
                and 0 <= g <= h
            )
            ix = j + (MENUS["fit"] if part == "valid" else 0)
            base = old[ix * len(STEPS) + STEPS.index(k)]
            demand(
                int(base["rank"]) == int(b)
                and int(base["iteration"]) == k
                and int(base["levels"]) == int(r["levels"])
            )
            if key == "unit" or k == 0:
                demand(
                    np.allclose(
                        [a, c], [float(base["relative"]), float(base["gain"])], atol=1e-9, rtol=1e-7
                    )
                )
            group = data.setdefault((part, k, key), {})
            demand(j not in group)
            group[j] = row
    demand(len(data) == 3 * len(STEPS) * len(CONTROLS))
    return data


def aggregate(data):
    summary = []
    paired = []
    for name in (*MENUS, "deep", "short", "all_synthetic"):
        part = name if name in MENUS else "synthetic"
        ix = (
            list(range(MENUS[name]))
            if name in MENUS
            else [
                j
                for j, (n, _) in enumerate(SIZES)
                if name == "all_synthetic"
                or (name == "deep" and n in DEEP)
                or (name == "short" and n not in DEEP)
            ]
        )
        for k in STEPS:
            angles = {}
            for key in CONTROLS:
                cols = np.array([data[(part, k, key)][j] for j in ix], float).T
                a, b, c, d, e, t, g, h = cols
                summary.append(
                    dict(
                        group=name,
                        method=key,
                        n=len(a),
                        iteration=k,
                        median=np.median(a),
                        p90=np.quantile(a, 0.9),
                        worst=a.max(),
                        passes=np.sum(a < 1.10),
                        gain=np.median(c),
                        accepted=d.sum(),
                        rejected=len(a) * k - d.sum(),
                        invalid=e.sum(),
                        drift=t.max(),
                        elapsed=g.sum(),
                        wall=h.sum(),
                    )
                )
                angles[key] = (a, h)
            target, time = angles["exp"]
            for key in ("unit", "add"):
                control, wall = angles[key]
                delta = control - target
                # Do not let a nearly zero denominator create an apparent huge factor.
                live = target > 1 + 1e-8
                factors = np.maximum(0, control[live] - 1) / (target[live] - 1)
                median = float(np.median(factors)) if len(factors) else None
                wins = int((delta > 1e-8).sum())
                paired.append(
                    dict(
                        group=name,
                        control=key,
                        iteration=k,
                        n=len(ix),
                        wins=wins,
                        losses=int((delta < -1.0e-8).sum()),
                        factors=len(factors),
                        relative_ratio=np.median(control / target),
                        excess_ratio=median,
                        time_ratio=wall.sum() / time.sum(),
                        passes=int(wins == len(ix) and len(factors) == len(ix) and median >= 2),
                    )
                )
    return summary, paired


def run(verify):
    check_seals(
        "HICKORY-SCALE",
        "HICKORY-DESIGN",
        "JUNIPER-RUN-CODE",
        "JUNIPER-REPORT-CODE",
        "JUNIPER-SCALE",
        "JUNIPER-MENUS",
    )
    a, b = aggregate(raw())
    for name, rows in (("juniper_summary", a), ("juniper_paired", b)):
        if verify:
            demand(
                list(records(name))
                == [{k: str(v) if v is not None else "" for k, v in row.items()} for row in rows]
            )
        else:
            write(name, rows)
    for r in b:
        if r["iteration"] == 16 and r["group"] == "deep":
            print(r)


if __name__ == "__main__":
    demand(len(sys.argv) == 2 and sys.argv[1] in ("export", "verify"))
    run(sys.argv[1] == "verify")

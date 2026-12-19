"""Verify the finite rank examples and every extremal discrete probability law."""

import csv
import sys
from itertools import product

from src.data import RESULTS
from src.rowan import check
from src.velocity_store import check_seals
from src.walnut import dimension, entries, hypotheses, verify_small
from src.walnut_risk import continuous, enumerate_grid, first, minimize

from .common import write


def small():
    for v, k in product(range(1, 7), repeat=2):
        if hypotheses(v, k) <= 400:
            yield verify_small(v, k, 20261217 + v * 11 + k)


def trials():
    tables = {"walnut_" + k: [] for k in ("certificates", "extremes", "cost", "grid")}
    rows = tables["walnut_certificates"]
    best = {}
    for m in range(1, 31):
        for h in sorted({*range(min(m, 10) + 1), m}):
            x = minimize(m, h)
            if h == 1:
                check(x.radius == first(m))
            check(float(x.radius) <= continuous(h) + 1.0e-15)
            if m <= 10 and h <= m:
                check(x.radius == enumerate_grid(m, h, 2 * m))
            prev = best.get(h)
            if prev is None or x.radius > prev.radius:
                best[h] = x
            rows.append(
                dict(
                    size=m,
                    order=h,
                    radius=float(x.radius),
                    exact=str(x.radius),
                    iterations=x.rounds,
                    support=" ".join(map(str, x.nodes)),
                    coef=" ".join(map(str, x.coef)),
                    continuous=continuous(h),
                    worst=float(best[h].radius),
                    where=best[h].size,
                )
            )
            for k, p, q in x.pair():
                tables["walnut_extremes"].append(
                    dict(size=m, order=h, k=k, high=str(p), low=str(q))
                )
        for b in sorted({m + 1, 2 * m, 3 * m + 1, 50}):
            if b <= m:
                continue
            for h in sorted({*range(min(m, 10) + 1), m}):
                r = minimize(m, h, m + b)
                e = minimize(m, h)
                check(r.radius <= e.radius)
                if m <= 9:
                    check(r.radius == enumerate_grid(m, h, m + b))
                tables["walnut_grid"].append(
                    dict(
                        a=m,
                        b=b,
                        order=h,
                        radius=float(r.radius),
                        equal=float(e.radius),
                        exchange=r.rounds,
                        exhaustive=int(m <= 9),
                    )
                )
        for v in sorted({2 * m, 100, 10000}):
            for h in sorted({*range(min(m, 10) + 1), m}):
                err = float(best[h].radius)
                values = dict(
                    words=v,
                    maximum=m,
                    order=h,
                    hypotheses=hypotheses(v, m),
                    f1_rank=dimension(v, m),
                    entries=entries(v, m, h),
                    worst=err,
                    where=best[h].size,
                    mixed=err * 0.01 if h else "",
                )
                tables["walnut_cost"].append(values)
    return tables


def run(stage):
    check_seals("WALNUT-PLAN", "WALNUT-CORE", "WALNUT-CODE")
    if stage == "verify":
        check_seals("WALNUT-RANK", "WALNUT-RISK")
    tables = {"walnut_rank": list(small())} if stage in ("rank", "verify") else {}
    if stage in ("risk", "verify"):
        tables.update(trials())
    check(tables)
    for name, rows in tables.items():
        check(bool(rows))
        if stage == "verify":
            with (RESULTS / f"{name}.csv").open() as f:
                check(list(csv.DictReader(f)) == [{k: str(v) for k, v in x.items()} for x in rows])
        else:
            write(name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

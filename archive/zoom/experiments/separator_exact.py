"""Follow-up to the exact purchase model. Keep every comparison case."""

import gzip
import json
import sys
from itertools import product

from src.ceiling import ONE, Q, bellman, check
from src.ceiling_cases import random_case
from src.data import RESULTS
from src.separator import Line, Result, Test, bisect
from src.velocity_store import check_seals

from .ceiling_exact import PRICES
from .common import write
from .reader_replay import records

DEPT = (0, 1, 2, 4, 8)
FILE = RESULTS / "separator_proofs.jsonl.gz"


def dump(record):
    return [
        str(record.x),
        str(record.y),
        record.calls,
        [[str(s.origin), s.mask, str(s.slope), str(s.value)] for s in record.supports],
    ]


def restore(row):
    x, y, k, lines = row
    return Result(Q(x), Q(y), tuple(Line(Q(t), s, Q(m), Q(v)) for t, s, m, v in lines), int(k))


def settings():
    key = product(range(2, 6), (2, 3), range(6000, 6032), (True, False), PRICES)
    for j, (r, (n, m, seed, equal, price)) in enumerate(
        zip(records("ceiling_exact"), key, strict=True)
    ):
        check(
            int(r["row"]) == j
            and int(r["n"]) == n
            and int(r["states"]) == m
            and int(r["seed"]) == seed
            and bool(int(r["equal"])) == equal
            and float(r["price"]) == float(price),
            "Cases have changed",
        )
        points = random_case(seed, n, m, equal)
        yield j, r, Test(points, price), Test(points, price, flat=True), points


def evaluate():
    out = []
    loc = []
    with gzip.GzipFile(filename=str(FILE), mode="wb", mtime=0) as f:
        for j, r, task, flat, items in settings():
            rec = task.solve()
            alt = flat.solve()
            f.write((json.dumps([j, dump(rec), dump(alt)], separators=(",", ":")) + "\n").encode())
            old = task.previous()
            best = task.apply(rec)
            free = task.free()
            result = bellman(items, task.case.price)
            solution = result.value
            naive = flat.apply(alt)
            near = task.hi == solution
            check(
                float(solution) == float(r["optimum"]) and near == bool(int(r["can_stop"])),
                "Prior optimum changed",
            )
            check(
                task.hi <= solution <= old <= free
                and solution <= best["separator"] <= free
                and solution <= naive["separator"] <= free
                and solution <= best["path"]
                and rec.y <= alt.y,
                "Incorrect bracketing",
            )
            check(
                (not near or result.optimal)
                and int(r["stop_upper"]) <= int(best["certified"]) <= int(near)
                and int(r["stop_naive"]) <= int(naive["certified"]) <= int(best["certified"])
                and (old > task.hi or best["certified"]),
                "Bad stop",
            )
            union = min(best["separator"], old)
            out.append(
                dict(
                    row=j,
                    can_stop=int(near),
                    stop=int(best["certified"]),
                    old_adjusted=int(old == task.hi),
                    flat=int(naive["certified"]),
                    old=int(r["stop_upper"]),
                    width=float(task.hi - task.lo),
                    t=float(rec.x),
                    t0=float(task.lo),
                    t1=float(task.hi),
                    best=float(rec.y),
                    required=float(task.mass),
                    between=int(task.lo < rec.x < task.hi),
                    calls=rec.calls,
                    supports=len(rec.supports),
                    optimum=float(solution),
                    informed=float(free),
                    previous=float(old),
                    joint=float(union),
                    exact=int(union == solution),
                    tight_free=int(free == solution),
                    **{k: float(v) for k, v in best.items() if k != "certified"},
                )
            )
            for depth in DEPT:
                lo, hi = bisect(task.lo, task.hi, task.oracle, depth, ONE / min(task.case.fees))
                check(lo <= rec.y <= hi, "Invalid bisection")
                loc.append(
                    dict(
                        row=j,
                        depth=depth,
                        width=float(hi - lo),
                        error=float(hi - rec.y),
                        stop=int(hi <= task.mass),
                        ruled_out=int(lo > task.mass),
                    )
                )
            if (j + 1) % 384 == 0:
                print(j + 1, "values checked", flush=True)
    write("separator_exact", out)
    write("separator_location", loc)


def replay():
    n = 0
    with gzip.open(FILE, "rt") as fp:
        for line, row, (j, earlier, task, flat, _) in zip(
            fp, records("separator_exact"), settings(), strict=True
        ):
            i, one, two = json.loads(line)
            check(i == int(row["row"]) == j, "Wrong proof")
            a = task.verify(restore(one))
            b = flat.verify(restore(two))
            check(
                int(row["stop"]) == int(a.y <= task.mass)
                and int(row["flat"]) == int(b.y <= flat.mass)
                and float(row["best"]) == float(a.y)
                and float(row["t"]) == float(a.x)
                and int(row["stop"]) <= int(earlier["can_stop"]),
                "Inconsistent witness",
            )
            n += 2
    print("verified", n, "independent certificates", flush=True)


if __name__ == "__main__":
    check_seals(
        "CEILING-PLAN",
        "CEILING-TEST-PLAN",
        "CEILING-EXACT",
        "CEILING-EXACT-CODE",
        "SEPARATOR-PLAN",
        "SEPARATOR-CODE",
    )
    if len(sys.argv) == 1:
        evaluate()
    else:
        check(sys.argv[1:] == ["replay"], "Expected replay argument")
    replay()

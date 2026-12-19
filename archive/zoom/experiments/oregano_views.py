"""Commit every physical interval and every deterministic tie before opening the answer key."""

import hashlib
import sys
from itertools import batched
from time import perf_counter as clock

import numpy as np

from src.borage import requests
from src.data import CACHE
from src.guten import WIDTHS, check
from src.oregano import ARMS
from src.oregano_answer import RULES
from src.oregano_display import (
    CONDITIONS,
    FIELDS,
    NAMES,
    PATHS,
    PICKS,
    SELECT,
    assemble,
    display,
)
from src.oregano_records import observed
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lupine_read import stamp
from .oregano_decide import restore

BLOCK = 128
HOME = CACHE / "oregano-layouts"
STATS = ("runs", "chosen", "summary", "score", "bounds")
REVIEW = PICKS + ("parent_complete_free",)


def verify_inputs(part):
    check(part in ("val", "eval"))
    check_seals(
        "OREGANO-PLAN",
        "OREGANO-ZOOM-PLAN",
        "OREGANO-FIELD",
        "OREGANO-PLACE",
        "OREGANO-ZOOM-CORE",
        "OREGANO-DISPLAY-CODE",
        "OREGANO-DECIDE-CODE",
        "LUPINE-READ-CODE",
        "ALMOND-LOCAL-" + part.upper() + "-SCORES",
        "ALMOND-SHARED-" + part.upper() + "-SCORES",
    )


def inputs(part):
    return zip(
        observed(part), requests(part, "almond_local"), requests(part, "almond_shared"), strict=True
    )


def path(part, j):
    return HOME / f"{part}-{j:03d}.npz"


def block(items, index, decisions, m):
    stack = []
    for i, (pair, a, b) in enumerate(items, index):
        stamp(m, pair[0])
        outcome = display(pair, (a, b))
        for h, entry in enumerate(outcome):
            check(
                all(np.array_equal(q.pointer, decisions["word"][i, h * len(RULES)]) for q in entry)
            )
        stack.append(outcome)
    return {
        k: np.asarray([[[getattr(q, k) for q in row] for row in t] for t in stack]) for k in STATS
    }


def validate(x, n):
    shape = (n, len(ARMS), len(CONDITIONS))
    check(x["runs"].shape == (*shape, len(PATHS), 3, 3, 2) and x["runs"].dtype.kind == "i")
    check(x["chosen"].shape == (*shape, len(SELECT)) and x["chosen"].max() < len(PATHS))
    check(x["summary"].shape == (*shape, len(FIELDS)) and x["summary"].min() >= 0)
    check(x["bounds"].shape == (*shape, 2, 3))
    v = x["score"]
    check(v.shape == (*shape, 3, 2, len(REVIEW), 3))
    check((v >= -1e-10).all() and (v <= 1 + 1e-10).all() and np.isfinite(v).all())
    check((v[..., 0, :, :, :] <= v[..., 2, :, :, :] + 1e-10).all())
    check((v[..., 2, :, :, :] <= x["bounds"][..., None, :] + 1e-9).all())
    check((np.diff(x["bounds"], axis=-1) >= -1e-10).all())


def amounts(part, n, y):
    summary, score, bound = y
    out = []
    for h, arm in enumerate(ARMS):
        for i, k in enumerate(CONDITIONS):
            for j, name in enumerate(REVIEW):
                for t, w in enumerate(WIDTHS):
                    a = score[h, i, :, :, j, t] / n
                    b = bound[h, i, :, t] / n
                    out.append(
                        dict(
                            part=part,
                            arm=arm,
                            condition=k,
                            rule=name,
                            width=w,
                            n=n,
                            **dict(zip(FIELDS, map(int, summary[h, i]), strict=True)),
                            rank_full=a[0, 0],
                            parent_full=a[0, 1],
                            rank_single=a[1, 0],
                            parent_single=a[1, 1],
                            rank_upper=a[2, 0],
                            parent_upper=a[2, 1],
                            rank_limit=b[0],
                            parent_limit=b[1],
                        )
                    )
    return out


def reopen(part):
    verify_inputs(part)
    check_seals("OREGANO-" + part.upper() + "-DISPLAYS")
    stamps = table(f"oregano_{part}_displays")
    count = 0
    for j, row in enumerate(stamps):
        n = int(row["n"])
        f = path(part, j)
        check(row["part"] == part and j == int(row["block"]) and count == int(row["offset"]))
        check(f.stat().st_size == int(row["bytes"]) and digest(f) == row["sha"])
        with np.load(f) as z:
            x = dict(z)
        validate(x, n)
        for k in range(n):
            data = [
                assemble(p, c)
                for arm, u in zip(x["runs"][k], x["chosen"][k], strict=True)
                for p, c in zip(arm, u, strict=True)
            ]
            runs = np.concatenate(data)
            check(runs.shape == (len(NAMES), 3, 3, 2))
            yield runs, x["summary"][k], x["chosen"][k]
        count += n
    check(count == SIZES[part][0])


def execute(part, act):
    check(act in ("export", "verify"))
    verify_inputs(part)
    if act == "verify":
        check_seals("OREGANO-" + part.upper() + "-DISPLAYS")
    predictions = restore(part)
    m = hashlib.sha256()
    HOME.mkdir(exist_ok=True)
    records = []
    totals = None
    start = clock()
    count = 0
    for j, items in enumerate(batched(inputs(part), BLOCK)):
        tick = clock()
        x = block(items, count, predictions, m)
        solved = clock() - tick
        n = len(items)
        validate(x, n)
        f = path(part, j)
        check(f.exists() or act == "export")
        sha = save(f, x)
        v = [x[k].sum(0) for k in ("summary", "score", "bounds")]
        totals = v if totals is None else [a + b for a, b in zip(totals, v, strict=True)]
        records.append(
            dict(
                part=part,
                block=j,
                offset=count,
                n=n,
                methods=len(NAMES),
                positions=n * len(NAMES) * 3,
                records=m.hexdigest(),
                sha=sha,
                bytes=f.stat().st_size,
                solving=solved,
                elapsed=clock() - start,
            )
        )
        count += n
        print(part, act, j, count, round(solved, 2), round(clock() - start, 2), sha, flush=True)
    check(count == SIZES[part][0] and m.hexdigest() == str(predictions["records"]))
    for label, rows in (("displays", records), ("exposures", amounts(part, count, totals))):
        name = f"oregano_{part}_" + label
        if act == "export":
            write(name, rows)
        for r, v in zip(table(name), rows, strict=True):
            check(all(str(t) == r[k] for k, t in v.items() if k not in ("solving", "elapsed")))
    print(part, act, count, count * len(NAMES) * 3, m.hexdigest(), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])

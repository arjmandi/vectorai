"""Place and verify every ungraded screen, retaining only local numerical data."""

import hashlib
import sys
import time

import numpy as np

from src.chervil import stream
from src.data import CACHE
from src.guten import check
from src.kapok import SIZES
from src.kapok_bank import chunks
from src.kapok_bank import stream as banks
from src.kapok_decisions import stream as decisions
from src.kapok_inputs import stamp
from src.moringa_layout import METHODS, SCHEDULE, apply, validate
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .kapok_select import chosen
from .moringa_pilot import choose

HOME = CACHE / "moringa"


def seals(part):
    check(part in ("val", "eval"))
    check_seals(
        "KAPOK-SELECTED",
        "KAPOK-" + part.upper() + "-DECISIONS",
        "MORINGA-PLAN",
        "MORINGA-SOLVE-PLAN",
        "MORINGA-CORE",
        "MORINGA-PILOT",
        "MORINGA-PILOT-CODE",
        "MORINGA-LAYOUT-PLAN",
        "MORINGA-LAYOUT",
        "MORINGA-VIEWS-CODE",
    )
    check(choose(table("moringa_pilot")) == 17)


def path(part, j):
    return HOME / f"screens-{part}-{j:04d}.npz"


def reopen(part):
    seals(part)
    check_seals(f"MORINGA-{part.upper()}-VIEWS")
    n = 0
    for j, (r, b) in enumerate(
        zip(table(f"moringa_{part}_views"), table(f"kapok_{part}_decisions"), strict=True)
    ):
        check(all(r[k] == b[k] for k in ("part", "block", "offset", "pages", "inputs", "distinct")))
        f = path(part, j)
        check(int(r["offset"]) == n and int(r["block"]) == j)
        check(digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"]))
        with np.load(f) as z:
            d = validate(dict(z))
        check(int(r["pages"]) == len(d["runs"]) and int(r["methods"]) == len(METHODS))
        for i in range(len(d["runs"])):
            yield {k: v[i] for k, v in d.items()}
        n += len(d["runs"])
    check(n == SIZES[part])


def run(part, act):
    check(act in ("export", "verify", "reopen"))
    seals(part)
    if act == "reopen":
        print("reopened", part, sum(1 for _ in reopen(part)), flush=True)
        return
    name = f"moringa_{part}_views"
    HOME.mkdir(exist_ok=True)
    if act == "verify":
        check_seals(f"MORINGA-{part.upper()}-VIEWS")
    prev = table(name) if act == "verify" else None
    winners, cut = chosen()
    m = hashlib.sha256()
    started = time.perf_counter()
    ready = started
    n = 0

    def pages():
        nonlocal n
        for p, b, r in zip(stream(part), banks(part), decisions(part), strict=True):
            stamp(m, p)
            yield apply(p, b, r, winners, cut)
            n += 1
            if n % 64 == 0:
                print(part, act, n, round(time.perf_counter() - started, 2), flush=True)

    rows = []
    for j, (r, chunk) in enumerate(
        zip(table(f"kapok_{part}_decisions"), chunks(pages()), strict=True)
    ):
        check(m.hexdigest() == r["inputs"] and int(r["pages"]) == len(chunk))
        series, measured = zip(*chunk, strict=True)
        finish = time.perf_counter()
        values = validate({k: np.stack([item[k] for item in series]) for k in series[0]})
        f = path(part, j)
        if prev is not None:
            check(f.exists())
        sha = save(f, values)
        end = time.perf_counter()
        row = {k: r[k] for k in ("part", "block", "offset", "pages", "inputs", "distinct")}
        row.update(methods=len(METHODS), sha=sha, bytes=f.stat().st_size)
        if prev is None:
            row.update(placement=finish - ready, storage=end - finish)
            for (c, k), dt in zip(SCHEDULE, np.sum(measured, axis=0), strict=True):
                row[f"{c.family}_{c.rule}_{k}"] = float(dt)
        else:
            check(all(str(v) == prev[j][k] for k, v in row.items()))
        rows.append(row)
        ready = end
    check(n == SIZES[part])
    if prev is None:
        write(name, rows)
    else:
        check(len(rows) == len(prev))
    print("verified", part, n, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

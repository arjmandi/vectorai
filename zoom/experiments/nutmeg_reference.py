"""Keep a local read-only comparison ledger after every display and score is fixed."""

import sys
import time

import numpy as np

from src.caraway import normalized
from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import CACHE, RESULTS
from src.guten import check
from src.kapok_bank import stream as banks
from src.kapok_decisions import stream as decisions
from src.lupine_grade import header
from src.moringa_grade import position
from src.nutmeg_reference import MEASURES, NAMES, OLDER, compare, encode
from src.oregano_zoom import position as grade
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def path(part):
    check(part in ("val", "eval"))
    return CACHE / f"nutmeg-{part}-reference.npz"


def historical(part):
    from .ginkgo_ledger import read

    key = part.upper()
    check_seals(
        "NUTMEG-REFERENCE-PLAN",
        "NUTMEG-REFERENCE",
        "NUTMEG-REFERENCE-CODE",
        f"OREGANO-{key}-ZOOM",
        f"MORINGA-{key}-ZOOM",
        "OREGANO-ZOOM-CORE",
        "MORINGA-ZOOM-CORE",
        "KAPOK-SELECTED",
    )
    with np.load(RESULTS / f"oregano_{part}_zoom.npz") as a:
        earlier = dict(a)
    with np.load(RESULTS / f"moringa_{part}_zoom.npz") as a:
        recent = dict(a)
    return read(part), earlier, recent


def capture(part, base):
    from .kapok_select import chosen
    from .moringa_views import reopen
    from .oregano_decide import restore
    from .oregano_grade import thresholds
    from .oregano_views import reopen as older

    best, cut = chosen()
    old = restore(part)
    old_cut = thresholds()
    n = len(base["flags"])
    left = np.empty((n, len(MEASURES), len(OLDER), 3), bool)
    right = np.empty((n, len(MEASURES), len(NAMES), 3), bool)
    titles = []
    now = time.perf_counter()
    for i, (p, b, r, d, q, item) in enumerate(
        zip(
            stream(part),
            banks(part),
            decisions(part),
            reopen(part),
            older(part),
            tags(part),
            strict=True,
        )
    ):
        s, j, title, earlier, t = item
        check((s, j, title, earlier) == (p.shard, p.j, normalized(p.s["title"]), base["flags"][i]))
        check(np.array_equal(header(t)[:4], base["head"][i]))
        titles.append(title)
        left[i] = grade(p, t, q, old, old_cut, i)[0]
        right[i] = position(p, b, r, d, t, best, cut)[0]
        if (i + 1) % 500 == 0:
            print("audit", part, i + 1, round(time.perf_counter() - now, 2), flush=True)
    check(len(titles) == n and np.array_equal(group_ids(titles), base["groups"]))
    return encode(left, right)


def read(part):
    check_seals("NUTMEG-" + part.upper() + "-REFERENCE")
    (r,) = table("nutmeg_" + part + "_reference")
    f = path(part)
    check(digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"]))
    with np.load(f) as a:
        data = dict(a)
    return compare(part, *historical(part), data)


def run(part, act):
    check(act in ("export", "verify", "replay"))
    if act == "replay":
        q = read(part)
        print("checked", part, len(q["groups"]), len(q["names"]), flush=True)
        return
    now = time.perf_counter()
    earlier = historical(part)
    data = capture(part, earlier[0])
    f = path(part)
    check(act == "export" or f.exists())
    sha = save(f, data)
    result = compare(part, *earlier, data)
    row = dict(
        part=part,
        n=len(result["groups"]),
        titles=len(np.unique(result["groups"])),
        methods=len(result["names"]),
        direct=int(result["direct"].sum()),
        matched=int(result["matched"].sum()),
        bytes=f.stat().st_size,
        sha=sha,
    )
    k = f"nutmeg_{part}_reference"
    if act == "export":
        write(k, [dict(**row, seconds=time.perf_counter() - now)])
    else:
        check_seals(f"NUTMEG-{part.upper()}-REFERENCE")
    (ref,) = table(k)
    check(all(str(v) == ref[name] for name, v in row.items()))
    print("verified", part, len(result["groups"]), len(result["names"]), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

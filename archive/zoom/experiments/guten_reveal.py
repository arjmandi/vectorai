"""Commit every adaptive order and display with all grades sealed."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_acquire import EXACT, MENU, NAMES, audit, measure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_forecast import load
from .guten_show import address_hash
from .reader_replay import records

DECISION = OUT / "guten-inspection.json"
TIMERS = ("individual", "prefix", "all", "controls", "search")


def open_run(split):
    check(split in ("val", "test"))
    check_seals(
        "GUTEN-INSPECTION-PLAN",
        "GUTEN-INSPECT",
        "GUTEN-ACQUIRE",
        "GUTEN-REVEAL",
        "GUTEN-BANK",
        "GUTEN-" + split.upper() + "-VIEWS",
    )
    if split == "val":
        return None
    check_seals("GUTEN-INSPECTION-CHOICE")
    name = json.loads(DECISION.read_bytes())["cap"]
    check(name in NAMES)
    return name


def path(split):
    return OUT / f"guten-{split}-orders.npz"


def join(groups):
    check(len(groups) > 0 and all(set(t) == set(groups[0]) for t in groups))
    return {k: np.stack([t[k] for t in groups]) for k in groups[0]}


def commit(f, ids, tables):
    arrays = join(tables)
    arrays["book"] = np.asarray(ids, "i4")
    with f.open("xb") as h:
        np.savez_compressed(h, **arrays)
    with np.load(f) as h:
        check(
            set(arrays) == set(h.files) and all(np.array_equal(h[k], v) for k, v in arrays.items())
        )


def read(split):
    chosen = open_run(split)
    check_seals("GUTEN-" + split.upper() + "-ORDERS")
    with np.load(path(split)) as f:
        arrays = dict(f)
    ids = arrays.pop("book")
    schedule = records("guten_" + split + "_orders")
    for j, (r, b, m) in enumerate(zip(schedule, ids, catalog(split), strict=True)):
        check(r["book"] == m["book"] == str(b) and r["input"] == m["input"])
        check(r["cap"] == (chosen or "each"))
        z = {k: v[j] for k, v in arrays.items()}
        audit(z, int(m["words"]), chosen)
        check(address_hash(z["starts"]) == r["views"] and address_hash(z["ordered"]) == r["orders"])
    return arrays


def run(split):
    chosen = open_run(split)
    tag = "guten_" + split + "_"
    file = path(split)
    check(not file.exists() and not (RESULTS / (tag + "orders.csv")).exists())
    stamp = records(tag + "forecasts")
    groups = []
    timers = []
    rows = []
    for m, c in zip(catalog(split), stamp, strict=True):
        z, info = load(m)
        check(c["sha"] == info["book"]["sha"] and c["book"] == m["book"])
        n = int(m["words"])
        q = int(m["questions"])
        start = clock()
        trials, times = zip(*(measure(z, i, n, chosen) for i in range(q)), strict=True)
        end = clock()
        v = join(trials)
        del trials
        audit(v, n, chosen)
        check(np.array_equal(v["bill"], z["reader_work"]))
        row = dict(
            book=m["book"],
            input=m["input"],
            observations=c["sha"],
            cap=chosen or "each",
            n=q,
            methods=len(EXACT if chosen is None else MENU),
            orders=address_hash(v["ordered"]),
            views=address_hash(v["starts"]),
            seconds=end - start,
        )
        groups.append(v)
        rows.append(row)
        for k, r in zip(NAMES, np.stack(times).sum(0), strict=True):
            timers.append(dict(book=m["book"], cap=k, n=q, **dict(zip(TIMERS, r, strict=True))))
        print(split, m["book"], len(groups), round(end - start, 3), row["methods"], flush=True)
    commit(file, [v["book"] for v in rows], groups)
    write(tag + "orders", rows)
    write(tag + "inspection_time", timers)
    print(split, "commit", digest(file), file.stat().st_size)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    run(sys.argv[1])

"""Recheck all GutenQA labels and attribute strict misses without changing a single rank."""

import csv
import gzip
import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import WIDTHS, check
from src.tulip import save
from src.velocity_store import check_seals
from src.yarrow import K, measure
from src.yarrow_report import book_rates, report

from .common import write
from .reader_replay import compare, records

PUBLIC = RESULTS / "yarrow.npz"


def capture():
    from .guten_data import COUNTS, catalog, inputs
    from .guten_marks import attach, labels

    with np.load(OUT / "guten_ranks.npz") as f:
        methods, ranks, order = f["methods"], f["ranks"], f["order"]
    check(ranks.shape == (100, 30, 20, 20))
    check(order.tolist() == [int(x["book"]) for x in catalog()])
    rows = []
    split = []
    for part in COUNTS:
        tags = labels(part)
        for meta in catalog(part):
            i = len(rows)
            key = int(meta["book"])
            check(key == order[i] and meta["split"] == part)
            book = inputs(meta)
            marks = attach(tags[key], book)
            found = measure(
                book.chunks, [m.target for m in marks], [m.original for m in marks], ranks[i]
            )
            split.append(part)
            rows.append(found)
            if (i + 1) % 5 == 0:
                print(part, i + 1)
    return dict(
        order=order,
        split=np.array(split),
        methods=methods,
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    )


def original(data, rates):
    check(compare(records("guten_targets"), list(book_rates(data))) == 100)
    with gzip.open(RESULTS / "guten_retrieval_books.csv.gz", "rt") as f:
        old = list(csv.DictReader(f))
    seen = set()
    for r in old:
        i = data["order"].tolist().index(int(r["book"]))
        j = data["methods"].tolist().index(r["method"])
        w = int(r["k"])
        check(data["split"][i] == r["split"] and w != 3 and int(r["n"]) == 30)
        t = (i, j, K.index(w))
        check(t not in seen)
        seen.add(t)
        prior = [float(r[name]) for name in ("hits", "discount", "original", "words")]
        check(np.allclose(prior, rates[t], rtol=0, atol=1e-10))
    check(len(seen) == 100 * 20 * 5)
    for part in ("val", "test"):
        widths = records(f"guten_{part}_availability")
        minimum = data["minimum"][data["split"] == part]
        for r, w in zip(widths, WIDTHS, strict=True):
            check(w == int(r["words"]) and minimum.size == int(r["questions"]))
            check((minimum == 0).sum() == int(r["missing"]))
            check(((0 < minimum) & (minimum <= w)).sum() == int(r["fits"]))
    print("verified", len(seen), "historical scores and both width panels")


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "YARROW-PLAN",
        "YARROW-CORE",
        "YARROW-CODE",
        "GUTEN-OBSERVATIONS",
        "GUTEN-RETRIEVAL-BOOKS",
        "GUTEN-TEST-REPORT",
        "GUTEN-SELECTION",
    )
    if mode != "export":
        check_seals("YARROW-RESULTS")
    if mode == "replay":
        with np.load(PUBLIC) as f:
            data = dict(f)
    else:
        data = capture()
    rates, tests = report(data)
    original(data, rates)
    if mode == "export":
        check(
            not PUBLIC.exists() and all(not (RESULTS / f"yarrow_{k}.csv").exists() for k in tests)
        )
        print(save(PUBLIC, data))
    elif mode == "verify":
        with np.load(PUBLIC) as f:
            check(set(f) == set(data) and all(np.array_equal(f[k], v) for k, v in data.items()))
    for name, panel in tests.items():
        key = "yarrow_" + name
        if mode == "export":
            write(key, panel)
        print(mode, key, compare(records(key), panel))


if __name__ == "__main__":
    run(*sys.argv[1:])

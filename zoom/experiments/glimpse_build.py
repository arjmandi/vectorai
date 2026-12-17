"""Build the positional index from only the edition and earlier shared parameters."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.glimpse import load, prepare
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .address_data import Estimate, source
from .common import write
from .reader_replay import records
from .story_data import HOME as SHELF
from .story_data import ids

HOME = CACHE / "glimpse"
SPLITS = {"train": 128, "val": 19, "test": 15}


def path(split, bid):
    ensure(split in SPLITS and str(bid).isdecimal())
    return HOME / f"{split}-{bid}.npz"


def one(split, bid, texts, estimate):
    dest = path(split, bid)
    a = clock()
    book = prepare(texts, estimate)
    b = clock()
    book.save(dest)
    c = clock()
    other = load(dest)
    d = clock()
    ensure(
        other.index == book.index
        and all(
            np.array_equal(getattr(book, k), getattr(other, k))
            for k in ("chapter", "data", "ptr", "length", "prior")
        )
    )
    return dict(
        split=split,
        book=bid,
        chapters=book.n,
        words=sum(len(v.split()) for v in texts),
        tokens=book.length.sum(),
        terms=len(book.index),
        postings=book.rows,
        numeric=sum(getattr(book, k).nbytes for k in ("length", "ptr", "data", "chapter", "prior")),
        priors=book.prior.nbytes,
        locations=book.rows * 10 * 4,
        bytes=dest.stat().st_size,
        setup=b - a,
        save=c - b,
        reopen=d - c,
        source=digest(SHELF / f"{split}-{bid}.source"),
        sha=digest(dest),
    )


def reopen(row):
    split, bid = row["split"], row["book"]
    dest = path(split, bid)
    ensure(dest.stat().st_size == int(row["bytes"]) and digest(dest) == row["sha"])
    book = load(dest)
    ensure(
        book.n == int(row["chapters"])
        and book.rows == int(row["postings"])
        and len(book.index) == int(row["terms"])
    )
    return book


def collection(split):
    check_seals("GLIMPSE-BOOKS")
    manifest = [v for v in records("glimpse_books") if v["split"] == split]
    ensure(len(manifest) == SPLITS[split] and len({v["book"] for v in manifest}) == len(manifest))
    return manifest


def run(trial):
    check_seals(
        "ADDRESS_SELECTION",
        "RECOGNITION_SELECTION",
        "GLIMPSE-PLAN",
        "GLIMPSE-WRITE",
        "GLIMPSE-BUILD",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    t0 = clock()
    model = Estimate()
    rows = []
    for split, count in SPLITS.items():
        local = []
        for bid in ids(split):
            texts = source(split, bid)
            if len(texts) < 2:
                continue
            row = one(split, bid, texts, model)
            local.append(row)
            print(
                split,
                bid,
                len(local),
                row["words"],
                row["postings"],
                row["bytes"],
                round(clock() - t0, 2),
                flush=True,
            )
            if trial and len(local) == 2:
                return
        ensure(len(local) == count)
        rows += local
    write("glimpse_books", rows)
    print(
        "verified",
        len(rows),
        sum(int(r["bytes"]) for r in rows),
        round(clock() - t0, 2),
        flush=True,
    )


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["trial"]))
    run(bool(sys.argv[1:]))

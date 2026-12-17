"""Replay stored prefixes at six different levels of vocabulary detail."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.glimpse_model import evaluate
from src.glimpse_policy import Panel
from src.glimpse_read import CAPS, DIRECT, Batch, reader
from src.glint import METHODS, VIEWS, visible
from src.portrait import ensure
from src.velocity_store import check_seals

from .emphasis_write import store_csv
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample
from .glimpse_score import SELECT, inspect


def unpack(stream):
    def make():
        for r in stream:
            yield dict(r, method="history") if r["method"] == "history_all" else r

    panel = Panel.load(make())
    panel.by["history_all"] = panel.by.pop("history")
    return panel


def filtered(book, query, view):
    keep = visible(book, view)[query.items]
    index = np.r_[np.int32(0), np.cumsum(keep, dtype=np.int32)]
    return query.items[keep], index[query.stops]


def record(book, bid, prompts, right, models, member):
    query = Batch.from_text(book.index, prompts)
    starts = np.r_[0, np.cumsum(np.bincount(right))[:-1]]
    rows = [
        dict(book=bid, chapter=int(c) + 1, reference=i - int(starts[c]) + 1, n=book.n)
        for i, c in enumerate(right)
    ]
    read = reader(book)
    for view in VIEWS:
        x, bill = read.batch(*filtered(book, query, view))
        for f in METHODS:
            z = evaluate(x, f, models.get(member.get(f)))
            metrics = inspect(z, right, f in DIRECT)
            for i, r in enumerate(rows):
                for j, cap in enumerate(CAPS):
                    yield dict(
                        **r,
                        method=f + "_" + view,
                        cap=cap,
                        words=int(query.sizes[i, j]),
                        terminal=int(query.sizes[i, j] == query.sizes[i, -1]),
                        distinct=int(bill[i, j, 0]),
                        postings=int(bill[i, j, 1 if f == "simple" else 2]),
                        **{k: a[i, j] for k, a in metrics.items()},
                    )


def run(split):
    check_seals(
        "GLINT-PLAN",
        "GLINT-GRID",
        "GLINT-RECORD",
        "GLIMPSE-CHOICE",
        "GLIMPSE-READER",
        "GLIMPSE-FIT",
        "GLIMPSE-MODELS",
        "GLIMPSE-SCORES",
    )
    ensure(split in ("val", "test"))
    if split == "test":
        check_seals("GLINT-CHOICE", "GLINT-VAL", "GLINT-ANALYSIS")
    start = clock()
    chosen = json.loads(SELECT.read_bytes())["models"]
    with np.load(FILE) as a:
        models = {k: a[k] for k in chosen.values()}
    buf = []
    n = 0
    for j, item in enumerate(collection(split)):
        b = reopen(item)
        bid = item["book"]
        qs, y = sample(split, bid, b.n)
        n += len(y)
        buf.extend(record(b, bid, qs, y, models, chosen))
        print(j + 1, bid, n, len(buf), round(clock() - start, 3), flush=True)
    ensure(
        n == {"val": 1312, "test": 949}[split]
        and len(buf) == n * len(VIEWS) * len(METHODS) * len(CAPS)
    )
    store_csv(RESULTS / f"glint_{split}_scores.csv.gz", buf)
    print("verified", split, n, len(buf), flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2)
    run(sys.argv[1])

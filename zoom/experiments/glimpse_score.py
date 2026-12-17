"""Collect first choices, ties and costs at each width. No source text is exported."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.glimpse_model import PENALTIES, evaluate, name
from src.glimpse_read import CAPS, DIRECT, FAMILIES, FLOOR, history_compare, stats
from src.portrait import ensure
from src.velocity_store import check_seals

from .emphasis_write import store_csv
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample

SELECT = OUT / "glimpse-choice.json"


def menu(chosen):
    models = {k: (k, None, False) for k in DIRECT}
    for mode in FAMILIES:
        trials = range(len(PENALTIES)) if chosen is None else [int(chosen[mode][-1])]
        for j in trials:
            key = name(mode, j)
            ensure(chosen is None or chosen[mode] == key)
            models[key] = (mode, key, False)
            if mode == "order":
                models[name("reverse", j)] = (mode, key, True)
    return models


def inspect(y, right, direct):
    ensure(y.ndim == 3 and y.shape[1] == len(CAPS) and np.isfinite(y).all())
    q, s, n = y.shape
    ensure(right.shape == (q,) and ((right >= 0) & (right < n)).all())
    value = y[np.arange(q), :, right]
    before = (y > value[:, :, None]).sum(2)
    ties = (y == value[:, :, None]).sum(2)
    winner = y.argmax(2)
    hit = winner == right[:, None]
    top = (before == 0) / ties
    h = np.r_[0.0, np.cumsum(1.0 / np.arange(1, n + 1))]
    rr = (h[before + ties] - h[before]) / ties
    best = np.partition(y, n - 2, axis=2)
    gap = best[:, :, -1] - best[:, :, -2]
    if direct:
        gap /= np.maximum(np.std(y, axis=2), FLOOR)
    ensure(
        (gap >= 0).all()
        and np.isfinite(gap).all()
        and (rr > 0.0).all()
        and (top <= rr + 1e-12).all()
    )
    return dict(
        winner=winner + 1, hit=hit.astype(int), ahead=before, ties=ties, top=top, rr=rr, gap=gap
    )


def observations(split, bid, book, prompts, right, models, choices):
    data, x, bill = stats(book, prompts)
    ref = history_compare(book, prompts)
    ensure(np.max(abs(ref - x[:, -1, :, 0])) < 1e-10)
    starts = np.r_[0, np.cumsum(np.bincount(right))[:-1]]
    base = [
        dict(split=split, book=bid, chapter=int(c) + 1, reference=i - int(starts[c]) + 1, n=book.n)
        for i, c in enumerate(right)
    ]
    rows = []
    for key, (mode, param, reverse) in menu(choices).items():
        y = evaluate(x, mode, None if param is None else models[param], reverse)
        out = inspect(y, right, mode in DIRECT)
        for i, v in enumerate(base):
            for j, cap in enumerate(CAPS):
                rows.append(
                    dict(
                        **v,
                        method=key,
                        cap=cap,
                        words=int(data.sizes[i, j]),
                        terminal=int(data.sizes[i, j] == data.sizes[i, -1]),
                        distinct=int(bill[i, j, 0]),
                        postings=int(
                            bill[i, j, 1] if mode in ("simple", "bm25") else bill[i, j, 2]
                        ),
                        **{k: f[i, j] for k, f in out.items()},
                    )
                )
    return rows


def run(split):
    check_seals(
        "GLIMPSE-PLAN",
        "GLIMPSE-BUILD",
        "GLIMPSE-READER",
        "GLIMPSE-FIT",
        "GLIMPSE-MODELS",
        "GLIMPSE-FIT-PLAN",
        "GLIMPSE-SCORES",
        "GLIMPSE-ANALYSIS",
    )
    ensure(split in ("val", "test"))
    selected = None
    if split == "test":
        check_seals("GLIMPSE-CHOICE", "GLIMPSE-VAL-REPORT")
        selected = json.loads(SELECT.read_bytes())["models"]
    rows = []
    n = 0
    start = clock()
    with np.load(FILE) as f:
        models = {k: f[k] for k in f.files}
    for j, row in enumerate(collection(split)):
        bid = row["book"]
        book = reopen(row)
        prompts, right = sample(split, bid, book.n)
        n += len(right)
        rows += observations(split, bid, book, prompts, right, models, selected)
        print(split, bid, j + 1, n, len(rows), round(clock() - start, 3), flush=True)
    ensure(
        n == (1312 if split == "val" else 949) and len(rows) == len(menu(selected)) * n * len(CAPS)
    )
    store_csv(RESULTS / f"glimpse_{split}_scores.csv.gz", rows)
    print("verified", split, n, len(rows), round(clock() - start, 3), flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2)
    run(sys.argv[1])

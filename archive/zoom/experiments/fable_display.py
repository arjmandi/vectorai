"""Freeze literal display decisions against the exact edition before opening marks."""

import json
import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.fable import check
from src.fable_model import BUDGETS, RULES
from src.fable_view import MODES, book, measure, methods
from src.velocity_store import check_seals

from .common import write
from .fable_data import catalog, inputs
from .fable_fit import records_path, saved
from .reader_replay import records

SELECT = OUT / "fable-choice.json"


def name(budget, split):
    check(budget in BUDGETS and split in ("val", "test"))
    return f"fable_{budget}_{split}"


def tag(budget, split):
    return "FABLE-" + budget.upper() + "-" + split.upper() + "-VIEWS"


def address(budget, split):
    return OUT / (name(budget, split) + ".npz")


def record(position):
    check(position.dtype == np.uint64)
    return sha256(position.tobytes()).hexdigest()


def choices(budget, split):
    if split == "val":
        return None
    check(split == "test")
    check_seals("FABLE-CHOICE")
    return json.loads(SELECT.read_bytes())[budget]


def modes(split):
    return tuple(MODES) if split == "test" else ("capped",)


def views(budget, split, no_write=False):
    key = name(budget, split)
    check_seals(
        "FABLE-PLAN",
        "FABLE-TEST",
        "FABLE-DATA",
        "FABLE-FLOW",
        "FABLE-FIT-CODE",
        "FABLE-FIT-PLAN",
        "FABLE-DISPLAY",
        "FABLE-" + budget.upper() + "-FIT",
    )
    select = choices(budget, split)
    dest = address(budget, split)
    check(no_write or not (dest.exists() or (RESULTS / (key + "_solver.csv")).exists()))
    start = clock()
    stats = []
    ledger = []
    sealed = {}
    signals = {r["story"]: r for r in records(records_path(budget))}
    for i, meta in enumerate(catalog(split)):
        story = meta["story"]
        n = signals[story]
        words, raw, pred = saved(meta, n)
        actual = inputs(meta)
        check(tuple(words) == tuple(len(t.split()) for t in actual.sections))
        check(len(actual.queries) == int(n["queries"]))
        for mode in modes(split):
            stamp = clock()
            position, verify = book(budget, mode, words, raw, pred, select)
            label = f"{story}_{mode}"
            check(position.shape == (len(methods(budget, select)), len(actual.queries), 3))
            cost = clock() - stamp
            check(label not in sealed)
            sealed[label] = position
            for v in verify:
                stats.append(dict(split=split, story=story, budget=budget, mode=mode, **v))
            ledger.append(
                dict(
                    split=split,
                    story=story,
                    budget=budget,
                    mode=mode,
                    input=meta["input"],
                    forecast=n["sha"],
                    sha=record(position),
                    queries=len(actual.queries),
                    sections=len(words),
                    methods=len(position),
                    bytes=position.nbytes,
                    seconds=cost,
                )
            )
        print(budget, split, i + 1, story, round(clock() - start, 3), flush=True)
    if no_write:
        with np.load(dest) as f:
            check(
                set(f.files) == set(sealed)
                and all(np.array_equal(f[k], v) for k, v in sealed.items())
            )
        print("checked", len(sealed))
        return
    write(key + "_solver", stats)
    write(key + "_views", ledger)
    np.savez_compressed(dest, **sealed)
    print("verified", len(sealed), len(stats), round(clock() - start, 3))


def timings(budget):
    split = "test"
    check_seals(
        "FABLE-DISPLAY", "FABLE-CHOICE", tag(budget, split), "FABLE-" + budget.upper() + "-FIT"
    )
    select = choices(budget, split)
    primary = select["path"]
    check(primary in RULES)
    winner = methods(budget, select).index(primary)
    signals = {r["story"]: r for r in records(records_path(budget))}
    out = []
    key = name(budget, split) + "_time"
    check(not (RESULTS / (key + ".csv")).exists())
    with np.load(address(budget, split)) as f:
        for i, meta in enumerate(catalog(split)):
            story = meta["story"]
            words, _, pred = saved(meta, signals[story])
            for j, mode in enumerate(modes(split)):
                expected = f[story + "_" + mode][winner]
                costs = measure(
                    pred, primary, words, mode, expected, [17593, i, j, BUDGETS.index(budget)]
                )
                out.extend(
                    dict(split=split, budget=budget, story=story, mode=mode, **t) for t in costs
                )
            print("timed", budget, i + 1, story, len(out), flush=True)
    write(key, out)


if __name__ == "__main__":
    check(len(sys.argv) == 3)
    level, stage = sys.argv[1:]
    if stage == "time":
        timings(level)
    else:
        views(level, stage.removeprefix("check-"), stage.startswith("check-"))

"""One viewport, three kinds of proposals. No evidence locations or answers are read."""

import sys
import time

import numpy as np

from src.data import RESULTS
from src.passage_paths import Paths
from src.scroll import Scroll, engine
from src.window_flow import ids

from .common import write
from .volume_data import BASE
from .window_books import LIMITS, MODES, TEST, inputs
from .window_schedule import saved

CLOCK = time.perf_counter_ns
CAP = ids(LIMITS)
SCALE = 10**12
METHODS = ("share", "inclusion", "tree", "bm_512", "bm", "term_all", "term_content")
DECISION = RESULTS / "window_addresses.npz"
MODES_OF_USE = ("nested", "free", "center")


def spatial(n, spans, weight, i):
    v = ids(spans, 2)
    if not np.isfinite(weight).all() or np.max(np.abs(weight), initial=0) > 10000:
        raise ValueError("Check prior scores")
    money = np.rint(SCALE * weight).astype(np.int64)
    solver = engine()
    runs = {}
    charge = {}
    for full in (True, False) if i % 2 else (False, True):
        start = CLOCK()
        state = solver.observations(n, CAP, v, money, full)
        charge[full] = CLOCK() - start
        runs[full] = Scroll.load(state)
    a, b = runs[False], runs[True]
    for key in ("credit", "free", "best", "start", "events", "optimum"):
        if not np.array_equal(getattr(a, key), getattr(b, key)):
            raise ArithmeticError("Sparse and dense plans differ")
    if np.any(a.states > np.cumsum(a.events) - np.arange(len(CAP))):
        raise ArithmeticError("Too many changes")
    if len(money):
        leads = np.argmax(money)
        c = int(np.sum(v[leads]) // 2)
    else:
        c = n // 2
    centered = np.clip(c - CAP // 2, 0, n - CAP)
    plans = ids(np.stack([a.start, a.free, centered]), 2)
    bills = dict(
        items=len(money),
        events=a.events.sum(),
        states=a.states.sum(),
        dense=b.states.sum(),
        value=a.optimum / SCALE,
        free=a.best.sum() / SCALE,
        table=a.table_bytes,
        table_dense=b.table_bytes,
        ns=charge[False],
        ns_dense=charge[True],
    )
    return plans, bills


def separate(ids, mass, length):
    cost = length[ids]
    order = np.lexsort((ids, -mass / cost))
    taken = np.zeros(len(ids), bool)
    masks = []
    charged = 0
    for limit in LIMITS:
        for i in order:
            if not taken[i] and charged + cost[i] <= limit:
                taken[i] = True
                charged += cost[i]
        masks.append(taken.copy())
    return np.packbits(np.stack(masks), axis=1)


def record(book, candidates, scores, i):
    length = np.diff(book.boundaries)
    ids = candidates["ids"][i]
    order = np.argsort(ids)
    address = ids[order]
    spans = np.column_stack((book.boundaries[:-1], book.boundaries[1:]))
    clock = CLOCK()
    p = Paths(candidates["p"][i], candidates["v"][i], candidates["q"][i])
    share = candidates["uses"][i]
    if not np.allclose(p.share, share, atol=2.0e-10, rtol=0.0):
        raise ArithmeticError("Inconsistent frozen law")
    inc = p.inclusion()
    law = CLOCK() - clock
    x = spans[address]
    tools = dict(
        share=(x, share[order]),
        inclusion=(x, inc[order]),
        tree=(x, candidates["tree"][i][order]),
        bm_512=(x, scores[i, address]),
        bm=(spans, scores[i]),
    )
    for key in MODES:
        codes = book.queries[i][key]
        v = np.bincount(codes, minlength=book.vocab + 1)[book.text]
        index = np.flatnonzero(v)
        tools["term_" + key] = (np.column_stack((index, index + 1)), v[index].astype(float))
    plans = []
    costs = []
    for j, key in enumerate(METHODS):
        loc, bill = spatial(len(book.text), *tools[key], book.id + i + j)
        costs.append(
            dict(
                book=book.id,
                index=i,
                method=key,
                n=len(book.text),
                law=law if j == 1 else 0,
                **bill,
            )
        )
        plans.append(loc)
    mask = separate(ids, share, length)
    return costs, np.stack(plans), mask, ids


def data(j):
    with np.load(BASE / f"scores-{j}.npz") as f:
        scores = f["bm"]
    with np.load(BASE / "explanations" / f"signals-{j}.npz") as f:
        predictions = {k: f[k] for k in f.files}
    return predictions, scores


def run(smoke):
    if not saved("books").exists():
        raise ValueError("Complete the known-request comparison first")
    engine()
    begin = CLOCK()
    timing = []
    records = []
    for j in TEST:
        book = inputs(j)
        pred, score = data(j)
        if len(book.queries) != len(score) or score.shape[1] != len(book.boundaries) - 1:
            raise ValueError("Unexpected source")
        for i in range(len(book.queries)):
            cost, starts, masks, candidates = record(book, pred, score, i)
            timing.extend(cost)
            records.append(dict(book=j, index=i, starts=starts, separate=masks, ids=candidates))
            if smoke and i == 5:
                print(len(timing))
                return
        print(j, len(records), len(timing), round((CLOCK() - begin) / 1.0e9, 3), flush=True)
    if len(records) != 1953:
        raise ArithmeticError("Missing comparisons")
    write("window_address", timing)
    body = {k: np.stack([r[k] for r in records]) for k in records[0]}
    body.update(dict(method=METHODS, mode=MODES_OF_USE, cap=CAP))
    if DECISION.exists():
        with np.load(DECISION) as f:
            if any(not np.array_equal(f[k], v) for k, v in body.items()):
                raise ArithmeticError("A frozen schedule changed")
    else:
        np.savez_compressed(DECISION, **body)
    print("sealed", len(records), round((CLOCK() - begin) / 1.0e9, 3), flush=True)


if __name__ == "__main__":
    run("smoke" in sys.argv)

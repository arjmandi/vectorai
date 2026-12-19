"""Choose the live scan on development, then verify every paid test interaction count."""

import sys
import time

import numpy as np

from src.edge_data import digest
from src.last_live import Coarse, Fine, best, query
from src.neighbor import FIRST, RULES, SLICE, make, plans, trace, unique
from src.neighbor_grade import primary
from src.neighbor_live import BILL, FORMS, Partial, buy, winner
from src.vertex_data import load, titles
from src.vertex_study import verify

from .common import write
from .last_kernel import atlas, read_record
from .neighbor_read import csv_rows, path, verify_menu

PANEL = 10


def policy(split):
    verify_menu(split)
    for name in ("LIVE", "CHOICES", "PILOT", "RESULTS"):
        verify(f"NEIGHBORS-{name}.sha256")
    selected = csv_rows("choices")
    if split == "test":
        verify("NEIGHBORS-TEST.sha256")
        verify("NEIGHBORS-PICK.sha256")
        menu = unique(selected)
        (choice,) = csv_rows("pick")
        form = int(choice["form"])
    else:
        menu = plans(csv_rows("prices"))
        form = 0
    idx = primary(selected, menu)
    return {r: (j, menu[j]) for r, j in idx.items()}, form


def reference(split, b):
    fn = path(split, b)
    receipt = next(row for row in csv_rows(split + "_records") if int(row["book"]) == b)
    if digest(fn) != receipt["sha256"]:
        raise ValueError("Invalid trace")
    with np.load(fn, allow_pickle=False) as t:
        return {name: t[name] for name in ("orders", "work", "truth", "first")}


def rehearse(prep, ids, plan, expected, cost, b, i):
    times = []
    order = np.random.default_rng(b * 8000 + i).permutation(FORMS)
    for repeat, seq in enumerate((order, order[::-1])):
        for form in seq:
            start = time.perf_counter_ns()
            reply = buy(ids[:58], prep, plan, 1, int(form))
            seconds = (time.perf_counter_ns() - start) * 1e-9
            np.testing.assert_array_equal(reply.ids, expected)
            np.testing.assert_array_equal(reply.cost, cost)
            times.append(dict(book=b, index=i, form=int(form), repeat=repeat, seconds=seconds))
    return times


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Wrong pilot")
    start = time.perf_counter()
    active, form = policy(split)
    shared = atlas()
    rows = []
    timings = []
    for b in titles(split):
        raw = read_record(b, split, "rate12", shared)
        full = Fine(raw, 8)
        partial = Partial(raw)
        audit = make(raw)
        cheap = Coarse(read_record(b, split, "word", shared))
        ref = reference(split, b)
        inputs = load(b, "ask")
        if split == "val":
            inputs = inputs[:PANEL]
        kept = np.zeros((3, 3, 4), np.int64)
        for i, x in enumerate(inputs):
            q = query(x)
            ids = best(cheap.full(q), 234)
            np.testing.assert_array_equal(ids[:32], ref["first"][i])
            prep = partial.prepare(q)
            # Finish all purchases before invoking either independent authority.
            replies = {}
            for name in RULES:
                j, plan = active[name]
                if name == "live" and split == "val":
                    timings.extend(
                        rehearse(
                            prep,
                            ids,
                            plan,
                            ref["orders"][i, j, SLICE[1]],
                            ref["work"][i, j, 1, list(BILL)],
                            b,
                            i,
                        )
                    )
                replies[name] = [buy(ids[:m], prep, plan, s, form) for s, m in enumerate(FIRST)]
            alt = full.prepare(q)
            np.testing.assert_array_equal(prep.table, alt.table)
            exhaustive = alt.read(full.all)
            np.testing.assert_array_equal(best(exhaustive, 32), ref["truth"][i])
            inverse = np.full(len(exhaustive), -1, "i")
            inverse[ids] = np.arange(len(ids))
            previous = trace(audit, ids, alt)
            for m, name in enumerate(RULES):
                j, plan = active[name]
                values = previous.point(m, plan.t)[0]
                for s, reply in enumerate(replies[name]):
                    np.testing.assert_array_equal(reply.ids, ref["orders"][i, j, SLICE[s]])
                    np.testing.assert_array_equal(reply.cost, ref["work"][i, j, s, list(BILL)])
                    pos = inverse[reply.ids]
                    if pos.min() < 0 or np.any(reply.scores > exhaustive[reply.ids]):
                        raise ArithmeticError("Unexpected returned score")
                    np.testing.assert_array_equal(reply.scores, values[pos])
                    exact = bool(np.all(reply.scores == exhaustive[reply.ids]))
                    success = bool(np.all(reply.ids == ref["truth"][i, : len(reply.ids)]))
                    kept[m, s] += np.array(
                        [success, success and not exact, reply.cost[1], reply.cost[2]]
                    )
        for m, name in enumerate(RULES):
            for s, k in enumerate((3, 8, 32)):
                win, approx, pairs, touched = kept[m, s]
                rows.append(
                    dict(
                        book=b,
                        rule=name,
                        k=k,
                        calls=len(inputs),
                        form=form,
                        correct=win,
                        correct_inexact=approx,
                        pairs=pairs,
                        distinct=touched,
                    )
                )
        print(split, b, len(inputs), round(time.perf_counter() - start, 3), flush=True)
    write(f"neighbor_{split}_checked", rows)
    if split == "val":
        choice = winner(timings, len(titles("val")) * PANEL * 2)
        print(choice, flush=True)
        write("neighbor_pilot", timings)
        write("neighbor_pick", [choice])
    print("verified", split, sum(r["calls"] for r in rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

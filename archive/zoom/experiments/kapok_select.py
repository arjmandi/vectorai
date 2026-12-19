"""Determine the eight choices and all thresholds before evaluation grading."""

import hashlib
import sys

import numpy as np

from src.caraway import normalized
from src.chervil import stream as pages
from src.chervil_labels import tags
from src.guten import check
from src.kapok_bank import stream as banks
from src.kapok_decide import COLUMNS, METHODS
from src.kapok_decisions import stream
from src.kapok_inputs import stamp
from src.kapok_learn import FAMILIES, SPECS
from src.kapok_response import Response
from src.kapok_scoring import decision, losses, select, thresholds
from src.lupine_grade import header
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def chosen():
    check_seals("KAPOK-SELECTED")
    z = table("kapok_selection")
    check(tuple(r["name"] for r in z) == METHODS[: len(SPECS)])
    winners = [i for i, r in enumerate(z) if int(r["chosen"])]
    check(tuple(SPECS[i][0] for i in winners) == FAMILIES)
    t = table("kapok_thresholds")
    keys = [(m, c) for m in METHODS for c in COLUMNS]
    check([(r["name"], r["score"]) for r in t] == keys)
    return winners, np.asarray([float(r["cut"]) for r in t]).reshape(len(METHODS), len(COLUMNS))


def calculate():
    examples = []
    values = []
    head = []
    m = hashlib.sha256()
    for p, b, rec, (shard, num, title, _, t) in zip(
        pages("val"), banks("val"), stream("val"), tags("val"), strict=True
    ):
        check((p.shard, p.j, normalized(p.s["title"])) == (shard, num, title) and len(t.text) <= 1)
        stamp(m, p)
        examples.append(decision(b, t, rec))
        values.append(rec[2:])
        head.append(header(t))
    check(m.hexdigest() == table("kapok_val_decisions")[-1]["inputs"])
    x, outer, support = zip(*values, strict=True)
    geom = Response(
        np.cumsum([0, *map(len, x)], dtype="i"), np.concatenate(support), np.vstack(outer)
    )
    raw, scores, good = zip(*examples, strict=True)
    y = np.concatenate(good)
    check(
        len(raw) == 887 and len(y) == 145553 and y.sum() == 209 and np.sum(head, axis=0)[2] == 314
    )
    raw = np.stack(raw)
    loss = losses(np.vstack(x), geom, y)
    winners, selection = select(raw, loss)
    cuts = thresholds(np.stack(scores), raw, 314)
    notes = [
        dict(name=t, score=v, cut=float(cuts[i, j]))
        for i, t in enumerate(METHODS)
        for j, v in enumerate(COLUMNS)
    ]
    return winners, cuts, selection, notes


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "KAPOK-DECIDE-PLAN",
        "KAPOK-TRAIN-CODE",
        "KAPOK-SELECT",
        "KAPOK-SELECT-CODE",
        "KAPOK-VAL-DECISIONS",
        "KAPOK-VAL-GRADED",
    )
    if act == "verify":
        check_seals("KAPOK-SELECTED")
    top, cut, t, v = calculate()
    for name, rows in [("kapok_selection", t), ("kapok_thresholds", v)]:
        if act == "export":
            write(name, rows)
        check(table(name) == [{k: str(x) for k, x in row.items()} for row in rows])
    if act == "verify":
        w, z = chosen()
        check(top == w and np.array_equal(cut, z))
    print("verified", len(t), len(v), [METHODS[i] for i in top], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

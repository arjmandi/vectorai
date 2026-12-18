"""Summarize actual replies for each policy after committing addresses for every book."""

import sys

import numpy as np

from src.guten import check
from src.poppy_decision import book, choose, labels
from src.poppy_evaluation import CHANGE, OUTPUT, evaluate, losses, unpack
from src.poppy_learn import target
from src.poppy_store import graph, inventory, read
from src.tulip import ROOT, save
from src.velocity_store import check_seals

from .common import write
from .poppy_inputs import REGISTERED, bundle
from .poppy_select import frozen
from .poppy_targets import FIELDS


def results(split):
    check(split in ("val", "test"))
    return ROOT / "results" / ("poppy_" + split + "_books.npz")


def run(split, action):
    check(action in ("export", "verify"))
    check_seals(
        "POPPY-FIT-PLAN",
        "POPPY-DECISION-CODE",
        "POPPY-SELECT-CODE",
        "POPPY-GRADE-CODE",
        "POPPY-FITTED",
        "POPPY-TARGET-CODE",
        "POPPY-" + split.upper() + "-TARGETS",
        "POPPY-LEARN-CODE",
    )
    if split == "test":
        check_seals("POPPY-COMMITTED", "POPPY-SELECTED")
    else:
        check_seals("POPPY-VAL-PLACEMENTS")
    config = book(REGISTERED)
    methods = labels(config)
    nested = np.array([k.mode == "nested" for k in config])
    books = []
    totals = []
    moves = []
    pack = zip(
        inventory(split),
        read(split + "_targets"),
        read(split + "_placements"),
        bundle(split),
        strict=True,
    )
    for r, ref, info, (m, _, cases, *_) in pack:
        check(r["book"] == m["book"])
        graph_data, old, _, _ = graph(r, False)
        check(old == REGISTERED)
        values = target(r, ref)
        index = frozen(r, info, methods)
        check(np.array_equal(index[:, -len(old) :], graph_data.index))
        check((index >= 0).all() and (index < graph_data.sizes[:, None, :]).all())
        locations = index + graph_data.start[:, None, :]
        scores, changes = evaluate(values[locations], FIELDS, losses(cases, index), nested)
        books.append(int(r["book"]))
        totals.append(scores)
        moves.append(changes)
        if len(books) % 5 == 0:
            print(split, len(books), len(methods), flush=True)
    d = dict(
        policies=np.asarray(REGISTERED),
        names=np.asarray(methods),
        books=np.asarray(books),
        values=np.stack(totals),
        paths=np.stack(moves),
        metrics=np.asarray(OUTPUT),
        change=np.asarray(CHANGE),
    )
    check(unpack(d)[0] == config)
    f = results(split)
    if action == "verify":
        check(f.exists())
    save(f, d)
    if split == "val":
        rates = d["values"][..., :2].sum(0) * (100.0 / 480)
        picked = choose(config, rates)
        if action == "export":
            write("poppy_choice", picked)
        check(read("choice") == [{k: str(v) for k, v in row.items()} for row in picked])
        for r in picked:
            print(
                r["kind"],
                r["goal"],
                r["name"],
                round(r["worst"], 4),
                round(r["answer"], 4),
                round(r["hit"], 4),
            )
    print("verified", split, action, len(books), len(methods))


if __name__ == "__main__":
    run(*sys.argv[1:])

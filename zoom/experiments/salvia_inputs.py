"""Join already committed displays to references. Never change chosen locations."""

import sys
from collections import Counter

import numpy as np

from src.cress_grade import load, selected
from src.cress_store import open_book, table
from src.data import key
from src.guten import check
from src.poppy_decision import book, decide, labels
from src.poppy_store import graph, inventory, read
from src.salvia import CHANGE, DETAIL, METRICS, changes, grade, verify
from src.thyme import FORMER, INPUTS, grid
from src.tulip import ROOT, save
from src.velocity_store import check_seals

from .common import tokens
from .poppy_select import frozen

FILE = ROOT / "results" / "salvia_books.npz"


def grades(case, empty, ref, selection, base):
    q = tokens(case.question)
    r = tokens(ref)
    blank = tokens(empty)
    columns = []
    for h in range(3):
        choice = selection[:, h]
        v = [tokens(t) for t in case.reply[h]]
        raw = [Counter(tokens(" ".join(t))) for t in case.source[h]]
        check(len(v) == len(raw) == case.graph.widths[h])
        measurements = np.array([grade(q, y, r, s) for y, s in zip(v, raw, strict=True)])
        controls = [
            grade(q, blank, r, Counter()),
            grade(q, q, r, Counter()),
            grade(q, q + blank, r, Counter()),
        ]
        for j in choice[base]:
            controls.append(grade(q, q + v[j], r, raw[j]))
        columns.append(np.vstack([measurements[choice], controls]))
    return np.stack(columns, axis=1)


def inventory_data():
    a = load("test")
    subjects = selected()
    ids = [int(t["index"]) for t in subjects]
    chosen = [t["name"] for t in subjects]
    check(len(ids) == len(chosen) == 7)
    with np.load(ROOT / "results" / "poppy_test_books.npz") as f:
        names = f["names"].tolist()
        u = f["values"][..., [0, 2, 5]]
        check(np.array_equal(a.books, f["books"]))
    with np.load(ROOT / "results" / "thyme_books.npz") as f:
        raw = f["names"].tolist()[-128:]
        z = f["values"][:, -128:, :, [0, 2, 3]]
        check(np.array_equal(a.books, f["books"]))
    old = np.concatenate([a.scores[:, 0, ids, :, :1], a.extra[:, ids][:, :, :, [0, 3]]], axis=-1)
    previous = np.concatenate([u, z, old], axis=1)
    extra = [read("choice")[0]["name"], chosen[0]]
    methods = names + raw + chosen + list(DETAIL)
    base = np.array([methods.index(t) for t in (FORMER, *extra)])
    return a.books, names, raw, ids, methods, base, previous


def build():
    from .camellia_check import answer_data
    from .guten_data import catalog
    from .poppy_inputs import bundle

    books, old, raw, idx, names, base, reference = inventory_data()
    totals = []
    updates = []
    refs = answer_data(catalog("test"))
    entries = zip(
        inventory("test"),
        bundle("test"),
        read("test_placements"),
        table("test_commit"),
        strict=True,
    )
    for j, (record, (m, _, cases, empty, _, _), info, source) in enumerate(entries):
        check(int(m["book"]) == books[j] and record["book"] == m["book"] == source["book"])
        actual = sorted(refs[int(m["book"])])
        check([q for q, _ in actual] == [key(c.question) for c in cases])
        layout, policies, fields, x = graph(record)
        check(labels(book(policies)) == old)
        addr = frozen(record, info, old)
        keys, v = grid(x[:, [fields.index("local__" + f) for f in INPUTS]])
        check([k + "_" + mode for k in keys for mode in ("nested", "free")] == raw)
        finish = open_book(source, "finish")
        check(finish["names"][idx].tolist() == names[-len(DETAIL) - len(idx) : -len(DETAIL)])
        picks = finish["pick"][:, idx]
        rows = []
        for i, (case, (_, ref), blank, edges) in enumerate(
            zip(cases, actual, empty, layout.links(), strict=True)
        ):
            loc = layout.ptr[i * 3 : i * 3 + 4]
            scores = [v[s:t] for s, t in zip(loc, loc[1:], strict=False)]
            selection = np.vstack([addr[i], decide(scores, edges), picks[i]])
            rows.append(grades(case, blank, ref, selection, base))
        y = np.sum(rows, axis=0)
        check(
            np.allclose(y[: -len(DETAIL)][:, :, [0, 12, 15]], reference[j], atol=1.0e-10, rtol=0.0)
        )
        totals.append(y)
        updates.append(np.sum([changes(t) for t in rows], axis=0))
        if (j + 1) % 10 == 0:
            print("verified", j + 1, flush=True)
    t = np.stack(totals)
    w = np.stack(updates).astype("i2")
    verify(t, names, w)
    return dict(
        books=books, names=names, metrics=METRICS, counts=t, moves=w, change=CHANGE, source=base
    )


def replay():
    books, _, _, _, names, base, ref = inventory_data()
    with np.load(FILE) as f:
        check(np.array_equal(f["books"], books) and np.array_equal(f["source"], base))
        check(
            f["names"].tolist() == names
            and tuple(f["metrics"]) == METRICS
            and tuple(f["change"]) == CHANGE
        )
        t, w = f["counts"], f["moves"]
    verify(t, names, w)
    check(np.allclose(t[:, : -len(DETAIL)][:, :, :, [0, 12, 15]], ref, atol=1.0e-10, rtol=0.0))
    return names, base, t, w


def main(action):
    check_seals(
        "SALVIA-PLAN",
        "SALVIA-CORE",
        "SALVIA-INPUT-CODE",
        "POPPY-COMMITTED",
        "POPPY-GRADED",
        "POPPY-SELECTED",
        "CRESS-TEST-COMMITTED",
        "THYME-BOOKS",
        "THYME-CODE",
        "POPPY-SELECT-CODE",
        "POPPY-DECISION-CODE",
    )
    check(action in ("export", "verify", "replay"))
    if action == "replay":
        check_seals("SALVIA-BOOKS")
    else:
        if action == "verify":
            check(FILE.exists())
        print(save(FILE, build()))
    names, _, t, w = replay()
    print("verified", action, len(names), t.shape, w.shape)


if __name__ == "__main__":
    main(sys.argv[1])

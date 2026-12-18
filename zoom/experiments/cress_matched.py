"""Exhaustive paid length-only choices on the selected schedules, with identical bills."""

import sys

import numpy as np

from src.cress_access import books
from src.cress_finish import PAID, exposures, menu, pick
from src.cress_grade import GROUPS, flags, load, selected
from src.cress_store import open_book, table
from src.guten import check
from src.poppy_learn import target
from src.poppy_store import graph, read
from src.thyme import INPUTS, grid
from src.tulip import ROOT, save
from src.velocity_store import check_seals
from src.verbena_cost import subset

FILE = ROOT / "results" / "cress_matched_books.npz"


def names():
    rules, _ = grid(np.zeros((1, len(INPUTS))))
    return tuple(k + "_" + r for k in rules for r in ("nested", "free"))


def estimate(questions, data, book, indices):
    rows = []
    choices = np.array([flags()["owner"][i] for i in indices])
    for q, archive, price in exposures(book, questions, data):
        x = archive.measurements[:, [PAID.index(k) for k in INPUTS]]
        _, score = grid(x)
        masks = price.paid[choices]
        m = np.repeat(masks, score.shape[1], axis=0)
        s = np.tile(score.T, (len(choices), 1))
        select = pick(q, m, s).reshape(len(choices), 2 * score.shape[1], 3)
        rows.append(select)
    return np.stack(rows)


def run(grade, indices, action):
    result = []
    for j, ((r, run, records), v, t) in enumerate(
        zip(books("test"), table("test_orders"), read("test_targets"), strict=True)
    ):
        check(
            v["book"] == r["book"]
            and v["forecast"] == run["sha"]
            and int(r["book"]) == grade.books[j]
        )
        data = open_book(v, "orders")
        choose = estimate(records, data, r["book"], indices)
        layout, *_ = graph(r, False)
        tags = subset(layout.index, np.array([len(q.inputs) for q, _ in records]))[:, [0, 1, 3]]
        check(np.array_equal(tags.sum(0), grade.count[j]))
        y = target(r, t)
        scores = y[layout.start[:, None, None, :] + choose, :2]
        result.append(np.stack([scores[mask].sum(0) for mask in tags.T]))
        if (j + 1) % 10 == 0:
            print("verified", j + 1, flush=True)
    pack = dict(
        books=grade.books,
        controls=names(),
        subjects=indices,
        totals=np.stack(result),
        groups=GROUPS,
    )
    if action == "verify":
        check(FILE.exists())
    print(save(FILE, pack))


def matched(grade, indices):
    with np.load(FILE) as z:
        check(np.array_equal(z["books"], grade.books) and tuple(z["groups"]) == GROUPS)
        check(np.array_equal(z["subjects"], indices) and tuple(z["controls"]) == names())
        totals = z["totals"]
    check(
        totals.shape == (60, 3, len(indices), 128, 3, 2)
        and (totals >= 0).all()
        and np.isfinite(totals).all()
    )
    check((totals <= grade.count[:, :, None, None, None, None] + 1.0e-9).all())
    for i, idx in enumerate(indices):
        prefix = menu().choices[idx].plan.name
        for model, k in (("clip24", "normalized_clip24"), ("distinct", "distinct")):
            for rule in ("nested", "free"):
                j = menu().names.index(prefix + "_" + model + "_" + rule)
                h = names().index(k + "_" + rule)
                check(
                    np.allclose(grade.scores[:, :, j], totals[:, :, i, h], atol=1.0e-10, rtol=0.0)
                )
    return totals


def main(action):
    check(action in ("export", "verify", "replay"))
    check_seals(
        "CRESS-GRADE-PLAN",
        "THYME-CODE",
        "CRESS-MATCH-CODE",
        "CRESS-FINISH-CODE",
        "CRESS-TEST-GRADED",
    )
    indices = [int(t["index"]) for t in selected()[:3]]
    g = load("test")
    if action == "replay":
        check_seals("CRESS-MATCHED")
    else:
        check_seals(
            "CRESS-TEST-ORDERS", "CRESS-ACCESS-CODE", "POPPY-TEST-TARGETS", "POPPY-LEARN-CODE"
        )
        run(g, indices, action)
    y = matched(g, indices)
    print("verified", action, y.shape)


if __name__ == "__main__":
    main(sys.argv[1])

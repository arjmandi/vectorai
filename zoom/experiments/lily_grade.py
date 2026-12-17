"""Replay decisions. Grade on complete denominators including empty or unavailable answers."""

import numpy as np

from src.jury_choose import METHODS as OLD
from src.lily_choose import METHODS, scores
from src.lily_grade import audit, oracle, trajectory
from src.lily_model import check
from src.velocity_store import check_seals

from .common import write
from .damage_inputs import records
from .jury_choose import sequence
from .jury_fit import data_for, truth
from .jury_grade import DIAGNOSTICS, semantic
from .jury_grade import confirm as older
from .jury_inputs import indices
from .lily_choose import VISIBLE, confirm
from .lily_fit import restore
from .lily_prepare import read


def marks(panel, ids):
    if panel == "found":
        diag = dict(zip(DIAGNOSTICS, np.moveaxis(semantic(ids), -1, 0), strict=True))
        return diag.pop("em"), diag
    rows = {
        (int(r["item"]), int(r["mask"])): float(r["em"]) for r in records("cube_test_responses")
    }
    slots, _ = indices(panel)
    return np.array([[rows[i, slot] for slot in slots] for i in ids]), {}


def grade(panel):
    d = read(panel, (*VISIBLE, "times", "polarity", "empty", "ref", "hit", "weight"))
    inputs = {k: d[k] for k in VISIBLE}
    predicted = scores(inputs, restore(panel, inputs))
    y = truth(panel, d["ids"])
    errors = [dict(panel=panel, **t) for t in audit(d, predicted, y)]
    em, extra = marks(panel, d["ids"])
    check(em.shape == y.shape and np.all((em == 0) | (em == 1)))
    old = data_for(panel)
    check(np.array_equal(d["ids"], old["ids"]) and np.array_equal(d["times"], old["seconds"]))
    ref = {(v["family"], v["method"], int(v["prefix"])): v for v in records("jury_scores")}
    book = d["ids"] // 100000
    n = len(book)
    rows = []
    bybook = []
    for family in (panel, "book") if panel == "given" else (panel,):
        order = sequence(family)
        selected = confirm(family, inputs, predicted)
        original, _ = older(family, order, old)
        routes = {**original, **selected, "oracle": oracle(order, y)}
        check(tuple(routes) == (*OLD, *METHODS, "oracle"))
        first = y[:, order[:, 0]].mean(1)
        last = y[:, order[:, -1]].mean(1)
        for k, r in routes.items():
            detail = trajectory(order, r, y, d["polarity"], d["times"], ~old["known"], em, extra)
            for i in range(order.shape[1]):
                a = detail["f1"][:, i]
                row = dict(family=family, method=k, prefix=i + 1, questions=n, paths=len(order))
                for name in (*detail, *DIAGNOSTICS):
                    row[name] = detail[name][:, i].mean() if name in detail else ""
                if k in OLD or k == "oracle":
                    for key, v in ref[family, k, i + 1].items():
                        if key in detail and v != "":
                            check(abs(float(v) - row[key]) < 1e-10)
                for name, base in (("initial", first), ("final", last)):
                    row["wins_" + name] = int((a - base > 1e-10).sum())
                    row["losses_" + name] = int((a - base < -1e-10).sum())
                rows.append(row)
                for j in np.unique(book):
                    keep = book == j
                    b = dict(family=family, method=k, prefix=i + 1, book=int(j), n=int(keep.sum()))
                    for name in (
                        "f1",
                        "em",
                        "falls",
                        "lost",
                        "em_ever_lost",
                        "ever_drop",
                        "seconds",
                    ):
                        b[name] = detail[name][keep, i].sum()
                    bybook.append(b)
        print(family, n, len(order), len(routes), flush=True)
    return rows, bybook, errors


def main():
    check_seals(
        "LILY-OBSERVED",
        "LILY-GRADE-CODE",
        "JURY-RESULTS",
        "JURY-OBSERVED",
        "JURY-GRADE-CODE",
        "CUBE-TEST-REPLIES",
        "FINISH-BASE-RESULTS",
    )
    results = [grade(p) for p in ("found", "given")]
    for name, packs in zip(("scores", "works", "audit"), zip(*results, strict=True), strict=True):
        write("lily_" + name, [r for p in packs for r in p])
        print("verified", name, sum(map(len, packs)))


if __name__ == "__main__":
    main()

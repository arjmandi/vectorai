"""Read numeric cross-fits only. Test outcomes require a separate release."""

import numpy as np

from .guten import check
from .poppy_store import PER, address, graph, inventory, read
from .poppy_value import ORDER, ROUNDS, Book
from .tulip import digest
from .velocity_store import check_seals

MODEL_SHAPE = (len(ORDER), len(ROUNDS), 2, 2)


def target(row, ref):
    f = address(row["book"], "targets")
    check(
        ref["book"] == row["book"]
        and ref["features"] == row["sha"]
        and ref["nodes"] == row["nodes"]
    )
    check(row["split"] == ref["split"] and int(ref["questions"]) == PER and digest(f) == ref["sha"])
    with np.load(f) as z:
        check(z["fields"].tolist()[:2] == ["f1", "hit"])
        return z["y"]


def fitting():
    check_seals(
        "POPPY-FIT-PLAN",
        "POPPY-TARGET-CODE",
        "POPPY-VALUE-CODE",
        "POPPY-FIT-CODE",
        "POPPY-VAL-TARGETS",
        "POPPY-VAL-READ",
    )
    rows = inventory("val")
    data = []
    for r, ref in zip(rows, read("val_targets"), strict=True):
        check(r["split"] == "val")
        layout, _, names, x = graph(r)
        y = target(r, ref)[:, :2]
        data.append(Book(r["book"], x, names, layout.sizes, y).audit())
    return rows, data


def forecast(r, info):
    f = address(r["book"], "predictions")
    check(
        digest(f) == info["sha"]
        and info["input"] == r["sha"]
        and info["book"] == r["book"]
        and info["split"] == r["split"]
    )
    with np.load(f) as z:
        check(z["methods"].tolist() == list(ORDER) and tuple(z["rounds"]) == ROUNDS)
        y = z["predictions"]
    check(y.shape == (int(r["nodes"]), *MODEL_SHAPE) and np.isfinite(y).all())
    return y

"""Public numerical replay of the screen and interval comparisons."""

import sys

import numpy as np

from src.crocus import valid
from src.crocus_orders import ORDERS
from src.crocus_report import summary
from src.data import RESULTS
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab


def main(action):
    check_seals(
        "CROCUS-PLAN",
        "CROCUS-ORDERS-PLAN",
        "CROCUS-OBSERVED",
        "CROCUS-REPORT-CODE",
        "CROCUS-CORE",
        "CROCUS-ORDER-CODE",
        "VIOLET-OUTPUT",
        "ASTER-OUTPUT",
    )
    valid(action in ("export", "verify"))
    base = tab("violet_books")
    rows = tab("crocus_books")
    bounds = tab("crocus_bounds")
    older = {(r["method"], r["book"]): r for r in tab("aster_books") if r["prior"] == "none"}
    for r in bounds:
        q = older[r["method"], r["book"]]
        for k in ("free", "different", "positive", "negative", "n"):
            valid(q[k] == r[k])
        valid(int(q["exact"]) >= int(r["unlimited_calls"]))
    table = []
    paired = []
    with np.load(RESULTS / "crocus_permutations.npz") as f:
        books = f["books"]
        methods = list(map(str, f["methods"]))
        cost = f["cost"]
        valid(len(books) == 60 and len(methods) == 5 and np.array_equal(f["order"], ORDERS))
    for j, k in enumerate(methods):
        v, a = summary(rows, bounds, cost[:, j], base, books, k)
        table.extend(v)
        paired.extend(a)
        print(k, len(v), len(a), flush=True)
    for k, data in (("summary", table), ("paired", paired)):
        label = "crocus_" + k
        if action == "export":
            write(label, data)
        for a, b in zip(tab(label), data, strict=True):
            valid(a.keys() == b.keys())
            for key, v in b.items():
                valid(
                    a[key] == str(v)
                    or (
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(a[key]), v, rtol=1e-10, atol=1e-10)
                    )
                )
    print("verified", action, len(table), len(paired))


if __name__ == "__main__":
    main(sys.argv[1])

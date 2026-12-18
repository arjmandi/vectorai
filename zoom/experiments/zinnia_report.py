"""Public numerical analysis of the expanded verification menu."""

import sys

import numpy as np

from src.crocus import valid
from src.crocus_orders import ORDERS
from src.crocus_report import load
from src.data import RESULTS
from src.velocity_store import check_seals
from src.zinnia_report import summary

from .common import write
from .rooted_data import tab


def main(action):
    check_seals(
        "ZINNIA-PLAN",
        "ZINNIA-CORE",
        "ZINNIA-EXACT",
        "ZINNIA-BOOK-CODE",
        "ZINNIA-OBSERVED",
        "ZINNIA-REPORT-CODE",
        "CROCUS-OBSERVED",
        "CROCUS-CORE",
        "CROCUS-ORDER-CODE",
        "CROCUS-REPORT-CODE",
        "VIOLET-OUTPUT",
    )
    valid(action in ("export", "verify"))
    base = tab("violet_books")
    rows = tab("crocus_books")
    bounds = tab("crocus_bounds")
    visits = tab("zinnia_books")
    table = []
    paired = []
    with np.load(RESULTS / "crocus_permutations.npz") as f:
        books = f["books"]
        methods = list(map(str, f["methods"]))
        cost = f["cost"]
        valid(len(books) == 60 and len(methods) == 5 and np.array_equal(f["order"], ORDERS))
    for j, k in enumerate(methods):
        names, work, least, _ = load(rows, bounds, cost[:, j], base, books, k)
        v, a = summary(books, k, visits, names, work, least)
        table.extend(v)
        paired.extend(a)
        print(k, len(v), len(a), flush=True)
    for k, data in (("summary", table), ("paired", paired)):
        label = "zinnia_" + k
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

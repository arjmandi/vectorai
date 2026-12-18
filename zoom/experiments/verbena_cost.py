"""Aggregate committed price tables. No answer grade is read."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.poppy_store import graph, inventory
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.verbena_cost import CHARGES, CONDITIONS, POLICIES, charges, compare, subset
from src.verbena_order import NAMES, TARGETS

from .common import write
from .rooted_data import tab

FILE = RESULTS / "verbena_prices.npz"


def source():
    from .verbena_read import path

    check_seals("VERBENA-TEST-READ", "VERBENA-TEST-LIMIT", "VERBENA-TEST-COVER")
    tables = ["verbena_test_" + k for k in ("files", "limits", "cover")]
    hashes = [{r["book"]: r["sha"] for r in tab(t)} for t in tables]
    data = {(x["book"], x["target"], x["method"]): x for x in tab("verbena_test_cost")}
    books = []
    counts = []
    totals = []
    for r in inventory("test"):
        k = r["book"]
        books.append(int(k))
        layout = graph(r, False)[0]
        allfiles = []
        for kind, index in zip(("choices", "limits", "cover"), hashes, strict=True):
            f = path(k, kind)
            check(digest(f) == index[k])
            with np.load(f) as z:
                allfiles.append(dict(z))
        a, bounds, c = allfiles
        flags = subset(layout.index, a["details"][:, 1])
        table = charges(a["cost"], bounds["lower"], c["price"], flags)
        for t, name in enumerate(TARGETS):
            for j, v in enumerate(NAMES):
                row = data[k, name, v]
                check(np.array_equal(table[0, t, j], [int(row[s]) for s in CHARGES]))
        counts.append(flags.sum(0))
        totals.append(table)
    return dict(
        books=np.array(books),
        counts=np.stack(counts),
        totals=np.stack(totals),
        names=np.asarray(POLICIES),
        targets=np.asarray(TARGETS),
        conditions=np.asarray(CONDITIONS),
        charges=np.asarray(CHARGES),
    )


def record(file, mode, values):
    if mode == "export":
        write(file, values)
    for r, s in zip(tab(file), values, strict=True):
        check(r.keys() == s.keys())
        for k, t in s.items():
            if str(t) != r[k]:
                check(
                    isinstance(t, (float, np.floating))
                    and np.isclose(t, float(r[k]), atol=2e-10, rtol=2e-10)
                )


def main(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "VERBENA-PRICE-CODE",
        "VERBENA-GRADE-PLAN",
        "VERBENA-ORDER-CODE",
        "VERBENA-LIMIT-CODE",
        "AZALEA-REPORT-CODE",
    )
    if mode != "export":
        check(FILE.exists())
    if mode != "replay":
        save(FILE, source())
    with np.load(FILE) as z:
        check(
            len(set(z["books"])) == 60
            and tuple(z["names"]) == POLICIES
            and tuple(z["targets"]) == TARGETS
        )
        check(tuple(z["conditions"]) == CONDITIONS and tuple(z["charges"]) == CHARGES)
        first, second = compare(z["totals"], z["counts"])
    record("verbena_prices", mode, first)
    record("verbena_differences", mode, second)
    print("verified", mode, len(first), len(second))


if __name__ == "__main__":
    main(*sys.argv[1:])

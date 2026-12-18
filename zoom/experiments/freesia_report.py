"""Public numerical replay from anonymous counts."""

import sys

import numpy as np

from src.data import RESULTS
from src.freesia_report import summarize
from src.guten import check
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab


def check_cost(data):
    ids = data["books"]
    check(len(set(ids)) == 60 and len(ids) == 60)
    before = tab("freesia_legacy_reads")
    after = tab("freesia_combined_reads")
    for x, r, s, i in zip(data["charges"], before, after, ids, strict=True):
        check(i == int(r["book"]) == int(s["book"]))
        n = int(r["computed"])
        m = int(s["earlier"])
        p = int(s["computed"])
        check(np.array_equal(x, [i, n, m, p, p + m, n - m]))
        check(int(s["methods"]) == 226 and int(r["methods"]) == 89)
        check(n == int(r["distinct"]) and p + m == int(s["distinct"]) and n >= m)
    for k, target in (
        ("input_tokens", "logical_tokens"),
        ("output_tokens", "logical_answers"),
        ("n", "logical"),
    ):
        v = data["views"][:, :, :, list(data["metrics"]).index(k)].sum((1, 2))
        check(np.array_equal(v, [int(r[target]) for r in after]))


def main(action):
    check_seals(
        "FREESIA-PLAN",
        "FREESIA-RECORD",
        "FREESIA-GRADE-PLAN",
        "FREESIA-GRADE-CODE",
        "FREESIA-LEGACY",
        "FREESIA-COMBINED",
        "FREESIA-GRADED",
        "FREESIA-REPORT-CODE",
        "AZALEA-SELECTED",
        "MAGNOLIA-SELECTED",
    )
    check(action in ("export", "verify"))
    with np.load(RESULTS / "freesia_books.npz") as f:
        data = dict(f)
    check_cost(data)
    (chosen,) = tab("magnolia_choice")
    stats = summarize(data, chosen)
    for k, rows in stats.items():
        name = "freesia_" + k
        if action == "export":
            write(name, rows)
        for a, b in zip(tab(name), rows, strict=True):
            check(a.keys() == b.keys())
            for key, v in b.items():
                check(
                    str(v) == a[key]
                    or (
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(a[key]), v, rtol=1e-10, atol=1e-10)
                    )
                )
        print("verified", action, name, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

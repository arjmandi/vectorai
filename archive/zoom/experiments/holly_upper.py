"""Exhaustive integer test before opening the book forecasts."""

import sys

from src.guten import check
from src.holly_upper import census
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "HOLLY-PLAN",
        "HOLLY-CORE",
        "HOLLY-CODE",
        "HOLLY-EXHAUSTIVE",
        "HOLLY-UPPER-PLAN",
        "HOLLY-UPPER-CORE",
        "HOLLY-UPPER-CODE",
    )
    if act == "verify":
        check_seals("HOLLY-UPPER-EXHAUSTIVE")
    all_rows = []
    for n in range(1, 6):
        for w in range(1, n + 1):
            sub = census(n, w, 4)
            all_rows.extend(sub)
            print(n, w, sub[0]["laws"], sub[0]["conflicts"], sub[0]["loose"], flush=True)
    original = table("holly_exhaustive")
    for item, source in zip(all_rows, original, strict=True):
        check(
            all(
                int(source[k]) == item[k]
                for k in (
                    "words",
                    "width",
                    "weight",
                    "step",
                    "laws",
                    "records",
                    "classified",
                    "queries",
                    "ambiguous",
                )
            )
        )
        check(
            int(source["loose"])
            == item["old_loose"]
            == item["loose"] + item["improved"] - item["partial"]
        )
    name = "holly_upper"
    check(len(all_rows) == 60)
    if act == "export":
        write(name, all_rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in all_rows])


if __name__ == "__main__":
    run(*sys.argv[1:])

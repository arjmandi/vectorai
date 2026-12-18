"""Exhaustive integer test before opening the book forecasts."""

import sys

from src.guten import check
from src.holly import exhaustive
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals("HOLLY-PLAN", "HOLLY-CORE", "HOLLY-CODE")
    if act == "verify":
        check_seals("HOLLY-EXHAUSTIVE")
    all_rows = []
    for n in range(1, 6):
        for w in range(1, n + 1):
            sub = exhaustive(n, w, 4)
            all_rows.extend(sub)
            print(n, w, sub[0]["laws"], sub[0]["multiple"], sub[0]["loose"], flush=True)
    name = "holly_exhaustive"
    check(len(all_rows) == 60)
    if act == "export":
        write(name, all_rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in all_rows])


if __name__ == "__main__":
    run(*sys.argv[1:])

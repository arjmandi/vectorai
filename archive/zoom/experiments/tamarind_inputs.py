"""Audit query and document input columns independent of encoder execution."""

import sys

from src.guten import check
from src.sumac_data import table
from src.tamarind import verify_corpus
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals("TAMARIND-PLAN", "TAMARIND-CORE", "TAMARIND-INPUT-CODE")
    if act == "verify":
        check_seals("TAMARIND-INPUTS")
    for k, rows in verify_corpus().items():
        name = f"tamarind_{k}"
        if act == "export":
            write(name, rows)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])
        print("checked", name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

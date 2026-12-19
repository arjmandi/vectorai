"""Write addresses without answers, then reproduce all from scratch before grading."""

import sys

from src.guten import check
from src.tamarind_rank import PARTS, execute, recorded
from src.velocity_store import check_seals

from .tamarind_fit import lock
from .tamarind_read import confirm


def seals(part):
    check(part in PARTS)
    lock()
    check_seals("TAMARIND-FIT", "TAMARIND-RANK-CORE", "TAMARIND-RANK-CODE")
    if part == "check":
        check_seals("TAMARIND-TUNE-RANK", "TAMARIND-TUNE-GRADE")


def run(part, act):
    seals(part)
    check(act in ("export", "verify", "reopen"))
    save = act == "export"
    if not save:
        check_seals(f"TAMARIND-{part.upper()}-RANK")
    if act != "reopen":
        for name, rows in execute(part, save).items():
            confirm(f"tamarind_{part}_{name}", rows, save)
    x = recorded(part)
    print("sealed", part, x.shape, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

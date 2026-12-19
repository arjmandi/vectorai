"""Public numerical replay from anonymized rankings, hit counts and word costs."""

import sys

from src.book_roots import OUT, check, emit, read, seals
from src.book_roots_grade import align, budget_check, join
from src.book_roots_report import limits, report
from src.novel_control_data import CAPS

from .book_roots_grade import LOCK


def inputs(k):
    return read(OUT / f"book_roots_{k}.npz")


def run(act):
    check(act in ("export", "verify", "replay"))
    seals(*LOCK, "BOOK-ROOTS-PANELS", "BOOK-ROOTS-REPORT-CODE", "NOVEL-CONTROLS-TAIL-PANELS")
    if act != "export":
        seals("BOOK-ROOTS-RESULTS")
    first = inputs("ranks")
    oracle = inputs("limits")
    align(first, oracle)
    choices, changes, work = limits(first, oracle)
    tally, gains, books = [], [], []
    for name in ("ranks", *CAPS):
        if name == "ranks":
            panel = first
        else:
            local = inputs(name)
            old = read(OUT / f"novel_controls_{name}.npz")
            tail = read(OUT / f"novel_controls_tail_{name}.npz")
            budget_check(local, old)
            panel = join(local, join(old, tail))
        align(first, panel)
        x, y, z = report(name, panel)
        print(act, name, len(x), len(y), len(z), flush=True)
        tally.extend(x)
        gains.extend(y)
        books.extend(z)
    for k, data in (
        ("coverage", tally),
        ("paired", gains),
        ("books", books),
        ("oracle", choices),
        ("movement", changes),
        ("witnesses", work),
    ):
        emit(k, data, act)
        print(act, k, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

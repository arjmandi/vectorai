"""Grade the primary reader and verify archived raw-score placements on full books."""

import sys

import numpy as np

from src.book_roots import BOOKS, OUT, check, encoded, read, rows, save, seals, sha
from src.book_roots_grade import align, budget_check, cuts, envelope, join, ranks
from src.book_roots_read import display
from src.novel_control_data import CAPS
from src.novel_control_grade import combine, grade

from .book_roots_read import READ_SEALS, address, load
from .novel_control_grade import tags
from .novel_control_place import words_for

LOCK = (
    *READ_SEALS,
    "BOOK-ROOTS-WRITE",
    "BOOK-ROOTS-SCORED",
    "NOVEL-CONTROLS-PANELS",
    "BOOK-ROOTS-GRADE-PLAN",
    "BOOK-ROOTS-GRADE-CODE",
)


def one(b, expected):
    tasks = {}
    for path in ("model", "raw"):
        file = address(path, b)
        check(sha(file) == expected[b, path])
        tasks[path] = load(path, b)
    price = encoded(b, ("graph",))["graph"]["words"]
    check(np.array_equal(price, words_for(b)))
    target = tags(b, len(price))
    graphs = [ranks(target, z, price) for z in tasks.values()]
    panels = dict(ranks=join(*graphs), limits=envelope(target, tasks["model"], graphs[0]))
    for tag in CAPS:
        panels[tag] = join(*(grade(target, display(z, tag), price) for z in tasks.values()))
    return panels


def run(act):
    check(act in ("export", "verify"))
    seals(*LOCK)
    if act != "export":
        seals("BOOK-ROOTS-PANELS")
    lookup = {(int(r["book"]), r["path"]): r["sha"] for r in rows("book_roots_score")}
    check(len(lookup) == 2 * len(BOOKS))
    blocks = {}
    for b in BOOKS if act == "export" else reversed(BOOKS):
        blocks[b] = one(b, lookup)
        print(act, b, len(blocks[b]["ranks"]["book"]), flush=True)
    panels = {k: combine([blocks[b][k] for b in BOOKS]) for k in ("ranks", "limits", *CAPS)}
    for k, v in panels.items():
        align(panels["ranks"], v)
        cuts(v)
        if k in CAPS:
            budget_check(v, read(OUT / f"novel_controls_{k}.npz"))
        path = OUT / f"book_roots_{k}.npz"
        save(path, v, act)
        print(act, k, len(v), path.stat().st_size, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

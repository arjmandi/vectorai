"""Commit every location chosen by all readers and direct solvers before grading."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_scope import Guard
from src.guten import check
from src.mimosa import HOME
from src.mimosa_compare import settings
from src.mimosa_forecast import receipt
from src.mimosa_views import MODELS, POLICIES, display, pack, verify
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .guten_data import catalog, inputs
from .mimosa_choice import check_read
from .mimosa_fit import lock
from .mimosa_forecast import forecasts, options
from .mimosa_reader import commit


def seal(part):
    check_seals(
        "MIMOSA-VIEWS-PLAN",
        "MIMOSA-VIEWS-CORE",
        "MIMOSA-VIEWS-CODE",
        "MIMOSA-VAL-CHOICE",
        "MIMOSA-" + part.upper() + "-FORECAST",
        "MIMOSA-CHOICE-CODE",
    )
    if part == "test":
        check_seals("MIMOSA-VAL-GRADED")


def path(book):
    return HOME / (str(book) + "-views.npz")


def open_views(row):
    f = path(row["book"])
    check(f.stat().st_size == int(row["bytes"]) and digest(f) == row["sha"])
    with np.load(f) as z:
        return verify(dict(z))


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    lock(part)
    seal(part)
    if act == "verify":
        check_seals("MIMOSA-" + part.upper() + "-VIEWS")
    selection = settings(table("mimosa_choice"))
    allowed = options(part)
    check(all(s in allowed for s in selection) and tuple(p.meeting for p in selection) == MODELS)
    chosen = {o.name for o in selection}
    kept = [r for r in table("mimosa_" + part + "_forecast") if r["option"] in chosen]
    books = catalog(part)
    check(len(books) * len(selection) == len(kept))
    bank = {}
    rows = []
    old = None
    for row, (y, s, logits, features) in zip(kept, forecasts(part, selection), strict=True):
        if not bank:
            start = clock()
            meta = books[len(rows)]
            book = int(meta["book"])
            check(y.id == book and book != old)
            old = book
            source = inputs(meta)
            guard = Guard.make([w for chunk in source.chunks for w in chunk.split()])
        check(y.id == book and s.meeting not in bank)
        candidate, result = receipt(y, s, logits, features)
        check_read(row, candidate)
        bank[s.meeting] = display(y, guard, s, logits, result)
        if len(bank) == len(selection):
            check(tuple(bank) == MODELS)
            out = pack(bank)
            check(tuple(out["names"]) == POLICIES)
            f = path(book)
            check(f.exists() == (act == "verify"))
            sha = save(f, out)
            r = dict(
                book=book,
                identity=meta["input"],
                models=len(bank),
                policies=len(POLICIES),
                views=out["pieces"].size,
                runs=len(out["coords"]),
                bytes=f.stat().st_size,
                sha=sha,
            )
            open_views(r)
            rows.append(r)
            bank = {}
            print(
                act,
                part,
                len(rows),
                book,
                r["runs"],
                sha[:10],
                round(clock() - start, 3),
                flush=True,
            )
    check(not bank and len(rows) == len(books))
    commit("mimosa_" + part + "_views", rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

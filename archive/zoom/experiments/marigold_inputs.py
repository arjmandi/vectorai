"""Reopen position menus only. Generated answer strings and book grades stay closed."""

import csv
from itertools import chain

import numpy as np

from src.data import RESULTS
from src.freesia import displays
from src.freesia_book import PRIMARY
from src.guten import check
from src.marigold_menu import ACCESS, masks, methods, positions
from src.peony import Graph
from src.poppy_decision import book, labels
from src.poppy_store import inventory, read
from src.tulip_display import MENUS
from src.velocity_store import check_seals

from .freesia_read import records as old
from .poppy_inputs import REGISTERED
from .poppy_read import records as early
from .poppy_select import frozen
from .tulip_display import restore

REGULAR = list(REGISTERED) + ["tulip." + k for k in MENUS]
NAMES = methods(REGULAR)
ORDERED, PAID = masks(NAMES)


def ledger(key):
    with (RESULTS / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def enroll(split):
    check(split in ("val", "test"))
    check_seals(
        "MARIGOLD-PLAN",
        "MARIGOLD-DECISION-PLAN",
        "MARIGOLD-INPUT-CODE",
        "POPPY-SELECTED",
        "POPPY-COMMITTED" if split == "test" else "POPPY-VAL-PLACEMENTS",
        "POPPY-DECISION-CODE",
        "POPPY-SELECT-CODE",
        "PEONY-CORE",
        "FREESIA-READ-CODE",
        "POPPY-INPUT-CODE",
        "TULIP-DISPLAY-CODE",
        *(f"{n}-{split.upper()}-DISPLAYS" for n in ("AZALEA", "MAGNOLIA", "TULIP")),
    )
    choices = read("choice")
    names = labels(book(REGISTERED))
    ids = [int(t["index"]) for t in choices]
    check([names[k] for k in ids] == [z["name"] for z in choices])
    check(ACCESS == tuple("poppy_" + t["kind"] + "_" + t["goal"] for t in choices))
    inputs = zip(
        inventory(split),
        read(split + "_placements"),
        ledger("tulip_" + split + "_displays"),
        strict=True,
    )
    return [(r, z, t, ids, names) for r, z, t in inputs]


def cases(m, j, record):
    r, z, t, ids, names = record
    check(r["book"] == m["book"] == t["book"])
    raw = early(m, j) if m["split"] == "val" else old(m, "combined", j)[0]
    groups = raw + [("tulip", restore(m, t))]
    labels, views = displays(groups, PRIMARY)
    main = np.array([labels.index(k) for k in REGULAR])
    selected = frozen(r, z, names)[:, ids]
    out = []
    for i in range(30):
        # The 220 earlier screens are visited first, preserving their node IDs.
        g = Graph.make(views[i, main], ORDERED[: len(main)])
        for k in range(3):
            old_count = len(set(g.index[:220, k]))
            check((selected[i, :, k] < old_count).all() and old_count <= len(g.levels[k]))
        out.append((g, positions(g, selected[i], ORDERED)))
    return out


def flat(g):
    return tuple(chain.from_iterable(g.levels))

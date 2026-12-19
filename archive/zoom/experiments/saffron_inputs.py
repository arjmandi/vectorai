"""Reopen the frozen, unmarked layout menu and the same adapted reader."""

import numpy as np

from src.guten import check
from src.saffron import Menu, materialize, measured
from src.velocity_store import check_seals

from .anise_choose import from_paths
from .fennel_choose import from_saved
from .tarragon_controls import STEM
from .tarragon_place import inputs, read
from .tarragon_resolution import spaces


def choices(part):
    check(part in ("val", "eval"))
    t = part.upper()
    check_seals(
        "BORAGE-" + t + "-VIEWS", "TARRAGON-CONTROL-" + t, "TARRAGON-TRAINED-" + t + "-PATHS"
    )
    first = from_saved(part, "borage")
    extra = from_paths(part, STEM)
    new = read("trained", part)
    issued = inputs("trained", part)[1]
    check(len(first) == len(extra) == len(new) == len(issued) == (887 if part == "val" else 7830))
    return first, extra, new, issued


def records(part):
    a, b, c, issued = choices(part)
    for j, (e, s) in enumerate(spaces("trained", part)):
        rows = materialize(a[j], b[j], c[j])
        menu = Menu.from_entry(rows, e, issued[j])
        names, x = measured(e, issued[j], menu, s)
        check(np.isfinite(x).all())
        yield e, menu, names, x
    check(j + 1 == len(a))

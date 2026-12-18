"""Verify every public passage commitment and compare sealed paths at the same question."""

import sys

import numpy as np

from src import borage
from src import saffron_stats as stats
from src.caraway import normalized
from src.caraway_stats import ordered
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.saffron import materialize
from src.saffron_grade import oldtext, per_question
from src.tulip import save
from src.velocity_store import check_seals

from .anise_choose import from_paths
from .common import write
from .fennel_choose import from_saved, public
from .saffron_choices import saved
from .saffron_inputs import choices
from .tarragon_place import read


def events(part, views, flag):
    first = from_saved(part, "fennel")
    extra = from_paths(part, "anise")
    intervals = read("original", part)
    a, b, c, issued = choices(part)
    for j, (e, (s, pos, title, seen, t)) in enumerate(
        zip(borage.requests(part), tags(part), strict=True)
    ):
        check((e.shard, e.j, normalized(e.title)) == (s, pos, title))
        previous = materialize(first[j], extra[j], intervals[j])
        menu = materialize(a[j], b[j], c[j])
        result, oracle, book = per_question(e, issued[j], t, menu, views[j], flag)
        historical = oldtext(np.concatenate((previous, menu)), book)
        sizes = [1, bool(t.text), bool(t.long), bool(t.short)]
        yield title, seen, sizes, result, oracle, historical


def reproduce(d, part):
    check_seals("TARRAGON-" + part.upper() + "-GRADED")
    n = 4 + 3 * len(stats.old.NAMES)
    with np.load(RESULTS / f"tarragon_{part}_groups.npz") as f:
        for key in stats.PANELS[part]:
            name = key + "_counts"
            check(np.array_equal(ordered(d[name][:, :n]), f[name]))


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "replay", "verify"))
    stem = "saffron_" + part + "_"
    path = RESULTS / (stem + "groups.npz")
    check_seals(
        "SAFFRON-PLAN",
        "SAFFRON-PATH-PLAN",
        "SAFFRON-GRADE-CODE",
        "SAFFRON-" + part.upper() + "-CHOICES",
    )
    if act != "export":
        check_seals("SAFFRON-" + part.upper() + "-GRADED")
    if act == "replay":
        with np.load(path) as f:
            d = dict(f)
    else:
        views, flag = saved(part)
        d = stats.pack(events(part, views, flag), part, flag)
        del views
        save(path, d)
    reproduce(d, part)
    raw = []
    paired = []
    for key in stats.PANELS[part]:
        raw.extend(stats.describe(d, key))
        paired.extend(stats.paired(d, key))
        print("checked", key, len(raw), len(paired), flush=True)
    for key, rows in [("screens", raw), ("paired", paired)]:
        if act == "export":
            write(stem + key, rows)
        check(public(stem + key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", part, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

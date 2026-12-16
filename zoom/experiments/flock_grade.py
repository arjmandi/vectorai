"""Distant locations, nested words, and transfers among already scored arrivals."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.extent import BASE
from src.extent_grade import FIELDS
from src.flock_grade import SHARED, paired, set_rows, shelf, versions
from src.flock_view import METHODS, REFERENCES
from src.reciprocal_grade import Labels, populations, summarize
from src.reciprocal_view import WIDTHS
from src.vertex_study import verify

from .common import write
from .extent_read import FILE
from .flock_read import destination, validate
from .reciprocal_display import saved, view
from .rooted_data import files, load, tab
from .volume_data import gold


def combine(columns):
    return {k: np.concatenate(v) for k, v in columns.items()}


def assemble():
    for k in (
        "PLAN",
        "COMPARE",
        "FIT-CODE",
        "VAL",
        "TEST",
        "RECORD",
        "SELECT-CODE",
        "SELECT",
        "READ-CODE",
        "READ",
        "GRADE-CODE",
    ):
        verify(f"FLOCK-{k}.sha256")
    for k in ("RECIPROCAL-DISPLAY", "RECIPROCAL-RESULTS", "EXTENT-READ", "EXTENT-RESULTS"):
        verify(k + ".sha256")
    if digest(FILE) != tab("extent_display")[0]["sha256"]:
        raise ArithmeticError("Changed earlier bills")
    info, order, screens = (defaultdict(list) for _ in range(3))
    for (b, item), row, old in zip(
        files("test").items(), tab("flock_display"), tab("reciprocal_display"), strict=True
    ):
        if (
            int(row["book"]) != b
            or b != int(old["book"])
            or digest(destination(b)) != row["sha256"]
            or digest(saved(b)) != old["sha256"]
        ):
            raise ValueError("Check primary records")
        x = load(b, item)
        with np.load(destination(b)) as pages:
            t = dict(pages)
        words = np.array([len(p.split()) for p in x.docs])
        validate(t, words)
        with np.load(saved(b)) as prior:
            for name in REFERENCES:
                for s in ("rank", "zoom", "levels"):
                    key = name + "_" + s
                    t[key] = prior[key]
        ref = Labels.from_edition(x, gold(b))
        for k, r in ref.verify_sets().items():
            info[k].append(r)
        for name in (*METHODS, *REFERENCES):
            for depth in (8, 16, 32, 64, 128, 256, 512):
                screens[name, "rank", depth].append(ref.grade(t[name + "_rank"][:, :depth]))
            for depth in WIDTHS:
                screens[name, "zoom", depth].append(ref.grade(view(t, name, "zoom", depth)))
        order["paid"].append(set_rows(t["paid_rank"], ref))
        for name in SHARED:
            for tag, z in versions(name, t[name + "_rank"], t["paid_rank"]):
                order[tag].append(set_rows(z, ref))
    return combine(info), combine(order), combine(screens)


def parity(grades, stats):
    amount = 0
    for v in tab("extent_curves"):
        if v["method"] != "field":
            continue
        a = grades["incoming_reuse"][:, int(v["depth"]) - BASE].mean(0)
        if np.max(abs(a - [float(v[k]) for k in FIELDS])) > 1e-12:
            raise ArithmeticError("Changed group allocation")
        amount += 1
    ref = {(v["method"], v["view"], v["budget"], v["subset"]): v for v in tab("reciprocal_scores")}
    count = 0
    for v in stats:
        key = (v["method"], v["view"], str(v["budget"]), v["subset"])
        if key in ref:
            a = ref[key]
            if (
                v["hits"] != int(a["hits"])
                or abs(v["complete"] - float(a["complete"])) > 1e-12
                or abs(v["fraction"] - float(a["fraction"])) > 1e-12
            ):
                raise ArithmeticError("Changed reference")
            count += 1
    if count != 3 * 9 * 8 or amount != 505:
        raise ArithmeticError(f"Incomplete references {amount} {count}")
    return count, amount


def main():
    info, ranks, screens = assemble()
    masks = populations(info)
    stats = []
    for (tag, viewname, d), v in screens.items():
        stats.extend(summarize(info, v, tag, viewname, d))
    with np.load(FILE) as f:
        if not np.array_equal(f["book"], info["book"]):
            raise ArithmeticError("Unpaired schedules")
        table, levels, values = shelf(ranks, f["book"], masks, f["field"])
    print("verified", parity(values, stats), flush=True)
    contrasts = paired(screens, values, info["book"], masks)
    for v in levels:
        if v["tolerance"] == 0:
            print(v["method"], v["four_goals"], v["five_goals"], v["single"], flush=True)
    write("flock_views", stats)
    write("flock_shelves", table)
    write("flock_levels", levels)
    write("flock_effects", contrasts)


if __name__ == "__main__":
    main()

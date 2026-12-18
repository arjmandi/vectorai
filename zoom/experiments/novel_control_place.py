"""Verify every archived mask before opening an answer key. No annotations required."""

import sys
import time

import numpy as np

from src.data import RESULTS
from src.novel_control_data import TEST, check, public
from src.novel_control_place import ARCHIVE, archived, historic
from src.velocity_store import check_seals

from .novel_control_inputs import by_book, emit, load, rows

SEALS = (
    "NOVEL-CONTROLS-PLAN",
    "NOVEL-CONTROLS-PLACEMENT-PLAN",
    "NOVEL-CONTROLS-SOURCES",
    "NOVEL-CONTROLS-INPUTS",
    "NOVEL-CONTROLS-CODE",
)


def existing():
    with np.load(RESULTS / "window_addresses.npz", allow_pickle=False) as z:
        return {k: z[k] for k in ("book", "ids", "separate")}


def words_for(b):
    costs = np.array([len(t.split()) for t in public(b)[0]], dtype="i")
    check(int(costs.sum()) == int(by_book("novel_controls_inputs", b)["words"]))
    return costs


def generated(b, earlier):
    data = load(b)
    words = words_for(b)
    n = len(data["path"]["ids"])
    title = earlier["book"] == b
    check(n == int(title.sum()))
    for stage in ARCHIVE:
        start = time.perf_counter()
        views = archived(data, words, stage)
        same = (
            historic(views, earlier["ids"][title], words, earlier["separate"][title])
            if stage == "long"
            else 0
        )
        record = dict(
            book=b,
            schedule=stage,
            panels=n,
            rules=len(views.labels),
            placements=n * len(views.labels) * views.limits.shape[1],
            verified_masks=n * 4 if stage == "long" else 0,
            verified_visible=same,
            released=sum(map(len, views.choices)),
            signature=views.digest(),
        )
        yield record, views, time.perf_counter() - start


def locked(b, earlier):
    known = rows("novel_controls_legacy")
    for record, views, _ in generated(b, earlier):
        check({k: str(v) for k, v in record.items()} in known, b, record["schedule"])
        yield record["schedule"], views


def run(mode):
    check_seals(*SEALS)
    check(mode in ("pilot", "export", "verify"))
    base = existing()
    table = []
    costs = []
    for b in TEST:
        for record, _, seconds in generated(b, base):
            print(
                mode, b, record["schedule"], record["signature"][:16], round(seconds, 2), flush=True
            )
            table.append(record)
            costs.append(dict(book=b, schedule=record["schedule"], seconds=seconds))
        if mode == "pilot":
            return
    check(sum(r["verified_masks"] for r in table) == 4 * 1953)
    emit("legacy", table, mode)
    label = "legacy_" + ("first" if mode == "export" else "repeat")
    if not (RESULTS / f"novel_controls_{label}.csv").exists():
        emit(label, costs, "export")
    else:
        saved = rows("novel_controls_" + label)
        for a, b in zip(saved, costs, strict=True):
            check(
                a["schedule"] == b["schedule"]
                and int(a["book"]) == b["book"]
                and float(a["seconds"]) > 0
            )


if __name__ == "__main__":
    run(sys.argv[1])

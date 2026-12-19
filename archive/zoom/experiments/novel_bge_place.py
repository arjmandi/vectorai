"""Reproduce the 148 original placement signatures in the expanded layout."""

import sys
from time import perf_counter as clock

from src.novel_bge_place import STAGES, layout, placements
from src.novel_control_data import TEST, check, tokenizer
from src.novel_control_place import ARCHIVE
from src.velocity_store import check_seals

from .novel_bge_read import reopened
from .novel_control_inputs import emit, load, rows, source
from .novel_control_place import SEALS

PIN = (
    *SEALS,
    "NOVEL-BGE-PLAN",
    "NOVEL-BGE-CHECK",
    "NOVEL-BGE-CHOICE",
    "NOVEL-BGE-READ",
    "NOVEL-BGE-SCORED",
    "NOVEL-BGE-PLACEMENT",
    "NOVEL-CONTROLS-LEGACY",
)


def legacy():
    return {(int(r["book"]), r["schedule"]): r["signature"] for r in rows("novel_controls_legacy")}


def displays(b, codec, old):
    doc = source(b, codec)
    scores = reopened(b)
    rows = placements(doc, load(b), scores)
    for item in rows:
        stage = item.stage
        if stage in ARCHIVE:
            check(old[b, stage] == item.record.digest(148), b, stage)
        yield doc, item


def run(act):
    check(act in ("export", "verify", "pilot"))
    check_seals(*PIN)
    codec = tokenizer()
    old = legacy()
    views = []
    elapsed = []
    for b in TEST:
        start = t = clock()
        for doc, item in displays(b, codec, old):
            views.append(layout(doc, item))
            elapsed.append(
                dict(
                    book=b,
                    schedule=item.stage,
                    with_input_read=int(item.stage == "short"),
                    seconds=clock() - t,
                )
            )
            t = clock()
        print(act, b, len(views), round(clock() - start, 3), flush=True)
        if act == "pilot":
            return
    check([(v["book"], v["schedule"]) for v in views] == [(b, s) for b in TEST for s in STAGES])
    emit("bge_displays", views, act)
    emit("bge_layout_" + act, elapsed, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Recheck the shared archive. Grade only after all additional schedules have been bound."""

import sys

from src.data import RESULTS
from src.novel_control_data import TEST, check
from src.novel_control_grade import combine, grade
from src.novel_control_tail import compute
from src.velocity_store import check_seals

from .novel_control_grade import tags
from .novel_control_inputs import emit, load, rows, save
from .novel_control_place import words_for


def run(which):
    lock, mode = which.split("_")
    check(lock in ("place", "grade") and mode in ("export", "verify", "pilot"))
    check_seals(
        "NOVEL-CONTROLS-INPUTS",
        "NOVEL-CONTROLS-CODE",
        "NOVEL-CONTROLS-GRADE",
        "NOVEL-CONTROLS-TAIL-PLAN",
        "NOVEL-CONTROLS-TAIL-CODE",
    )
    if lock == "grade":
        check_seals("NOVEL-CONTROLS-TAIL-READY")
        expected = rows("novel_controls_extended")
    panel = {}
    placed = []
    for b in TEST:
        words = words_for(b)
        row, views = compute(b, load(b), words)
        print(which, b, row["long"][:12], flush=True)
        if lock == "place":
            placed.append(row)
        else:
            check({k: str(v) for k, v in row.items()} in expected, b)
            target = tags(b, len(words))
            for k, view in views.items():
                panel.setdefault(k, []).append(grade(target, view, words))
        if mode == "pilot":
            return
    if lock == "place":
        emit("extended", placed, mode)
    else:
        for k, items in panel.items():
            save(RESULTS / f"novel_controls_tail_{k}.npz", combine(items), mode)


if __name__ == "__main__":
    run(sys.argv[1])

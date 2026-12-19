"""Verify proposed addresses before measuring exact evidence coverage."""

import json
import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_data import TEST, VOLUMES, check
from src.novel_control_grade import Targets, check_again, combine, grade
from src.novel_control_place import ARCHIVE
from src.velocity_store import check_seals

from .novel_control_inputs import save
from .novel_control_place import SEALS, existing, locked, words_for


def tags(b, m):
    annotation = json.loads((VOLUMES / f"evaluation-{b}.json").read_bytes())
    return Targets.load(b, annotation, m)


def file(stage):
    check(stage in ARCHIVE)
    return RESULTS / f"novel_controls_{stage}.npz"


def run(mode):
    check_seals(*SEALS, "NOVEL-CONTROLS-LEGACY", "NOVEL-CONTROLS-GRADE")
    check(mode in ("export", "verify", "pilot"))
    old = existing()
    table = {stage: [] for stage in ARCHIVE}
    for b in TEST:
        # The full set for this book must match the preregistered predictions.
        views = dict(locked(b, old))
        price = words_for(b)
        targets = tags(b, len(price))
        for stage in ARCHIVE:
            result = grade(targets, views[stage], price)
            table[stage].append(result)
        print(mode, b, len(targets.groups), targets.eligible.sum(), flush=True)
        if mode == "pilot":
            return
    for stage in ARCHIVE:
        panel = combine(table[stage])
        check(int(panel["eligible"].sum()) == 1861 and len(panel["required"]) == 1953)
        if stage == "long":
            with np.load(RESULTS / "window_counts.npz", allow_pickle=False) as archive:
                check_again(panel, archive)
        save(file(stage), panel, mode)
        print(mode, stage, panel["hits"].shape, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

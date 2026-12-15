"""Compare simultaneous displays with the fixed directional and reselected alternatives."""

import csv
import json
import sys

import numpy as np

from src.clause_data import RESULTS, read
from src.sheet_grade import ballots, document, intervals, summarize

from .clause_calibrate import outfile
from .clause_grade import lock as verify_split
from .common import write
from .nest_solve import CAPS, NAMES, READERS, output
from .sheet_menu import predictions
from .sheet_report import CARDS


def grade(model, phase):
    if model not in READERS or phase not in ("dev", "test"):
        raise ValueError("Check fold")
    if phase == "test":
        verify_split("check")
    book = read(phase)
    ref = book.marks(release=phase == "test")
    spec = json.loads((CARDS / f"{model}.json").read_bytes())
    controls = ["joint", "joint_front", "joint_single", spec["direct"]]
    with np.load(predictions(model, phase)) as f:
        names = f["methods"].tolist()
        old = f["displays"][[names.index(k) for k in controls]]
    with np.load(output(model, phase)) as f:
        if f["names"].tolist() != NAMES:
            raise ValueError("Mismatch in output")
        masks = np.concatenate([f["views"], old])
    with np.load(outfile(model, phase)) as f:
        sign = f["guess"]
    data = []
    for i, r in enumerate(book.rows):
        data.append(
            document(
                masks[:, :, r],
                ref.marked[r],
                ref.tag[i],
                sign[i],
                book.words[r],
                book.cues[r],
                CAPS,
            )
        )
    names = NAMES + controls
    family = ["nested"] * len(NAMES) + ["prior"] * len(controls)
    stats, _, raw = summarize(data, names, family, CAPS)
    with open(RESULTS / f"sheet_{model}_{phase}.csv") as f:
        old = {(s["method"], s["cap"]): float(s["signed"]) for s in csv.DictReader(f)}
    for g in stats:
        if g["method"] in controls and not np.isclose(
            g["signed"], old[(g["method"], str(g["cap"]))], atol=1.0e-12
        ):
            raise ArithmeticError("Original result mismatch")
        if g["nested"] and g["drop"] != 0:
            raise ArithmeticError("Invalid nested output")
    diffs = intervals(
        raw, names, [("coupled", k) for k in controls + NAMES[:-1]], CAPS, ballots(len(book))
    )
    key = f"{model}_{phase}"
    write("nest_score_" + key, stats)
    write("nest_diff_" + key, diffs)
    np.savez_compressed(RESULTS / f"nest_marks_{key}.npz", names=names, **raw)
    print(key, {s["method"]: round(s["signed"], 7) for s in stats if s["cap"] == "average"})
    print(
        [
            (d["prior"], round(d["delta"], 7), round(d["lo"], 7), round(d["hi"], 7))
            for d in diffs
            if d["cap"] == "average" and d["group"] == "all" and d["prior"] in controls
        ]
    )


if __name__ == "__main__":
    for key in sys.argv[2:] or READERS:
        grade(key, sys.argv[1])

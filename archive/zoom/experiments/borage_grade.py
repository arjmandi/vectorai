"""Same freezing, calibration and reference metrics as the unadapted reader."""

import sys

import numpy as np

from src.borage import from_file, public, requests, thresholds
from src.chervil_field import METHODS, NULL
from src.chervil_labels import graded
from src.chervil_stats import MODES, TASKS, cutoffs, pack, report
from src.data import RESULTS
from src.fennel_labels import gather
from src.fennel_stats import pack as pack_views
from src.guten import check
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import accepted, from_saved
from .fennel_grade import grade


def read_qa(part, stem="borage"):
    d = from_file(part, stem)
    choices = d["choices"]
    scores = d["scores"]
    title, seen, truth, correct, mismatch, sup = zip(
        *graded(part, requests(part, stem), choices), strict=True
    )
    truth, seen, correct, mismatch = map(np.asarray, (truth, seen, correct, mismatch))
    proposed = choices != NULL
    check((correct <= proposed).all() and (correct <= truth[:, None]).all())
    oracle = cutoffs(scores, truth, proposed, correct)
    chosen = oracle if part == "val" else thresholds(stem)
    masks = (proposed & (scores >= chosen), proposed, proposed & (scores >= oracle))
    all_rows = np.ones(len(title), bool)
    subsets = (
        {part: all_rows} if part == "val" else {part: all_rows, "familiar": seen, "other": ~seen}
    )
    out = dict(oracle=oracle)
    for k, keep in subsets.items():
        labels = np.array(title)[keep]
        keys = list(sup[0])
        out[k + "_keys"] = np.array(keys)
        out[k + "_sum"] = np.asarray(
            [[item[z] for z in keys] for item, use in zip(sup, keep, strict=True) if use], "i"
        ).sum(0)
        for mode, mask in zip(MODES, masks, strict=True):
            out[k + "_" + mode] = pack(
                labels, truth[keep], mask[keep], correct[keep], mismatch[keep]
            )
    return out


def answer(part, action, stem="borage"):
    f = RESULTS / f"{stem}_{part}_qa.npz"
    if action != "replay":
        known = read_qa(part, stem)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        data = dict(z)
    if action != "replay":
        check(set(data) == set(known) and all(np.array_equal(known[k], v) for k, v in data.items()))
    rows = []
    pairs = []
    supply = []
    for group in (part,) if part == "val" else ("eval", "familiar", "other"):
        ss = dict(zip(data[group + "_keys"].tolist(), data[group + "_sum"].tolist(), strict=True))
        supply.append(dict(part=group, **ss))
        for mode in MODES:
            a, b = report(group, mode, data[group + "_" + mode])
            rows += a
            pairs += b
    opts = [
        dict(name=name, task=task, score=data["oracle"][i, j])
        for i, name in enumerate(METHODS)
        for j, task in enumerate(TASKS)
    ]
    for key, table in (
        (part + "_qa_summary", rows),
        (part + "_qa_paired", pairs),
        (part + "_qa_supply", supply),
        ("thresholds" if part == "val" else "eval_oracle", opts),
    ):
        if action == "export":
            write(stem + "_" + key, table)
        check(public(key, stem) == [{k: str(v) for k, v in row.items()} for row in table])
    print("verified", part, action, len(rows), len(pairs), len(supply))


def visible(part, stem="borage"):
    issued = accepted(from_file(part, stem), thresholds(stem))
    return pack_views(*gather(part, requests(part, stem), from_saved(part, stem), issued))


def run(part, stage, action):
    check(
        part in ("val", "eval")
        and stage in ("qa", "display")
        and action in ("export", "replay", "verify")
    )
    base = "BORAGE-" + part.upper()
    check_seals(
        "BORAGE-PLAN",
        "BORAGE-FITTED",
        "BORAGE-SCORE-CODE",
        "BORAGE-GRADE-CODE",
        base + "-CHOICES",
        base + "-SCORES",
        "CHERVIL-GRADE-CODE",
        "FENNEL-GRADE-CODE",
    )
    if part == "eval":
        check_seals("BORAGE-VAL-QA", "BORAGE-VAL-DISPLAY", "BORAGE-EVAL-VIEWS")
    if action != "export":
        check_seals(base + "-" + stage.upper())
    if stage == "qa":
        answer(part, action)
    else:
        check_seals(base + "-QA", base + "-VIEWS")
        grade(part, action, visible, "borage")


if __name__ == "__main__":
    run(*sys.argv[1:])

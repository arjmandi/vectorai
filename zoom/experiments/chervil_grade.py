"""Issue calibrated predictions and compare only against the same full population."""

import sys

import numpy as np

from src.chervil_field import METHODS, NULL
from src.chervil_labels import graded
from src.chervil_stats import MODES, TASKS, cutoffs, pack, report
from src.chervil_store import public, requests
from src.data import RESULTS
from src.guten import check
from src.velocity_store import check_seals

from .chervil_decide import from_file, thresholds
from .common import write


def build(which):
    d = from_file(which)
    issued = d["choices"]
    scores = d["scores"]
    title, seen, truth, good, mismatch, sup = zip(
        *graded(which, requests(which), issued), strict=True
    )
    truth, good, mismatch, seen = map(np.asarray, (truth, good, mismatch, seen))
    made = issued != NULL
    check((good <= made).all() and (good <= truth[:, None, :]).all())
    oracle = cutoffs(scores, truth, made, good)
    selected = oracle if which == "val" else thresholds()
    if which == "eval":
        check(np.array_equal(d["issued"], np.where(scores >= selected, issued, NULL)))
    offer = (made & (scores >= selected), made, made & (scores >= oracle))
    known = np.ones(len(issued), bool)
    subsets = (
        {which: known} if which == "val" else {"eval": known, "familiar": seen, "other": ~seen}
    )
    out = dict(oracle=oracle)
    for part, keep in subsets.items():
        labels = np.array(title)[keep]
        keys = list(sup[0])
        out[part + "_keys"] = np.array(keys)
        out[part + "_sum"] = np.asarray(
            [sum(row[key] for row, v in zip(sup, keep, strict=True) if v) for key in keys], "i"
        )
        for mode, mask in zip(MODES, offer, strict=True):
            out[part + "_" + mode] = pack(
                labels, truth[keep], mask[keep], good[keep], mismatch[keep]
            )
    return out


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "replay", "verify"))
    base = which + "_qa"
    if action != "export":
        check_seals("CHERVIL-" + ("SELECTED" if which == "val" else "GRADED"))
    check_seals(
        "CHERVIL-DECISIONS-PLAN",
        "CHERVIL-GRADE-CODE",
        "CHERVIL-DECIDE-CODE",
        "CHERVIL-" + which.upper() + "-CHOICES",
    )
    f = RESULTS / ("chervil_" + base + ".npz")
    if action != "replay":
        if which == "eval":
            check_seals("CARAWAY-LOCK-PLAN", "CARAWAY-EVAL-PREDICTIONS", "CHERVIL-SELECTED")
        known = build(which)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        data = dict(z)
    if action != "replay":
        check(set(data) == set(known) and all(np.array_equal(known[k], v) for k, v in data.items()))
    groups = ["val"] if which == "val" else ["eval", "familiar", "other"]
    total = []
    paired = []
    supply = []
    for part in groups:
        supply.append(
            dict(
                part=part,
                **dict(
                    zip(data[part + "_keys"].tolist(), data[part + "_sum"].tolist(), strict=True)
                ),
            )
        )
        for mode in MODES:
            a, b = report(part, mode, data[part + "_" + mode])
            total += a
            paired += b
    opts = [
        dict(name=name, task=task, score=data["oracle"][i, j])
        for i, name in enumerate(METHODS)
        for j, task in enumerate(TASKS)
    ]
    for key, rows in (
        (base + "_summary", total),
        (base + "_paired", paired),
        (base + "_supply", supply),
        ("thresholds" if which == "val" else "eval_oracle", opts),
    ):
        if action == "export":
            write("chervil_" + key, rows)
        else:
            for a, b in zip(rows, public(key), strict=True):
                check(set(a) == set(b))
                for k, v in a.items():
                    if str(v) != b[k]:
                        check(abs(float(v) - float(b[k])) < 1e-8)
    print("verified", which, action, len(total), len(paired), len(supply))


if __name__ == "__main__":
    run(*sys.argv[1:])

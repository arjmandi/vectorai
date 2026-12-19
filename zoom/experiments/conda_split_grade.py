"""Verify the mapping privately and reproduce scores from public passage counts."""

import sys

import numpy as np

from src.conda_split import METRICS, WIDTHS, check, describe, mapping, uncertainty
from src.data import RESULTS
from src.lantana_options import MAIN, MENU, chosen, policies
from src.myrtle_grade import joined
from src.palmetto_grade import BASE
from src.sumac_data import table
from src.velocity_store import check_seals

from .conda_split_source import BINDINGS, load
from .lantana_grade import prior
from .palmetto_inputs import commit

LOCKS = (
    "CONDA-SPLITS-PLAN",
    "CONDA-SPLITS-LIMIT-PLAN",
    "CONDA-SPLITS-INPUTS",
    "CONDA-SPLITS-CODE",
    "LANTANA-CHOSEN",
    "LANTANA-GRADED",
    "LANTANA-GRADE-CODE",
    "LANTANA-GRADE-CORE",
    "LANTANA-TEST-VOTES",
    "LANTANA-FIT-CORE",
)


def inputs(act):
    from src.clover_grade import aggregate
    from src.lilac import structure

    from .lantana_fit import opened

    check_seals(*LOCKS)
    current = [load(j) for j in range(len(BINDINGS))]
    a = current[0]
    folds, records = mapping(a, current[1:])
    check(folds.shape == (700,) and [t["passages"] for t in records] == [140] * 5)
    check(
        list(dict.fromkeys(r["PassageID"] for r in a))
        == list(dict.fromkeys(k[0] for k in structure(a)))
    )
    # Confirm that row order and labels reproduce the earlier anonymous counts.
    data = opened("test")["votes"]
    picks = chosen(table("lantana_choice"))
    cols = [picks[MAIN], picks["direct"]]
    with np.load(RESULTS / "lantana_passages.npz", allow_pickle=False) as z:
        counts = z["count"]
        values = z["values"][:, :, cols, :]
    ref = aggregate(a, data[:, :, cols])
    check(np.array_equal(values, ref["values"]) and np.array_equal(counts, ref["count"]))
    pos = {r["SampleID"]: i for i, r in enumerate(a)}
    for j, part in enumerate(current[1:], 1):
        ids = np.array([pos[r["SampleID"]] for r in part])
        check(len(ids) == len(np.unique(ids)))
        comp = aggregate(part, data[ids][:, :, cols])
        check(np.array_equal(comp["count"].sum(0), counts[folds == j].sum(0)))
        check(np.array_equal(comp["values"].sum(0), values[folds == j].sum(0)))
    for j, r in enumerate(records, 1):
        r.update(bytes=BINDINGS[j][1], blob=BINDINGS[j][2], sha=BINDINGS[j][3])
    commit("conda_split_files_check", records, act)
    commit("conda_split_map", [dict(order=i, fold=k) for i, k in enumerate(folds)], act)


def report(act):
    check_seals(*LOCKS, "CONDA-SPLITS-MAPPED")
    if act != "export":
        check_seals("CONDA-SPLITS-SCORED")
    records = table("conda_split_map")
    check([int(r["order"]) for r in records] == list(range(700)))
    folds = np.array([int(r["fold"]) for r in records])
    check(np.array_equal(np.bincount(folds), [0, 140, 140, 140, 140, 140]))
    picked = chosen(table("lantana_choice"))
    with np.load(RESULTS / "lantana_passages.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in BASE}
    sources = [(policies(), a), *prior()]
    names, counts = joined(sources)
    values = np.concatenate([q["values"][:, 1:, :, :] for _, q in sources], axis=2)
    earlier = [i for i, r in enumerate(MENU) if r.eligible("direct")] + list(
        range(len(MENU), len(names))
    )
    check(len(set(earlier)) == len(earlier) == 3057)
    menu = {"gradient": [picked[MAIN]], "direct": [picked["direct"]], "previous": earlier}
    cols = [picked[MAIN], picked["direct"]]
    check(cols[1] in earlier and cols[0] not in earlier)
    check(choices_match(values, counts, cols))
    out = describe(folds, counts, values, names, menu)
    check(
        [
            r["total"]
            for r in out["totals"]
            if r["metric"] == "available" and r["role"] == "previous"
        ]
        == [710, 823, 835]
    )
    out["paired"] = uncertainty(folds, counts, values[:, :, cols, :])
    for key, rows in out.items():
        commit("conda_split_" + key, rows, act)


def choices_match(values, counts, cols):
    archive = table("lantana_summary")
    for j, width in enumerate(WIDTHS):
        for i in cols:
            (r,) = [r for r in archive if r["name"] == MENU[i].tag and int(r["width"]) == width]
            for k, metric in enumerate(METRICS):
                check(int(r[metric]) == int(values[:, j, i, k].sum()))
                check(int(r[metric + "_n"]) == int(counts[:, k].sum()))
    return True


if __name__ == "__main__":
    stage, mode = sys.argv[1:]
    check(stage in ("inputs", "report") and mode in ("export", "verify"))
    (inputs if stage == "inputs" else report)(mode)

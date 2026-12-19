"""Attach training-only labels to the five proposed passages and verify each response."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mimosa_teach import P, label_file, targets
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.yarrow_views import SequenceIndex

from .common import write
from .mimosa_inputs import reopen, seal


def lock():
    seal()
    check_seals(
        "MIMOSA-INPUTS",
        "MIMOSA-TEACH-PLAN",
        "MIMOSA-TEACH-CORE",
        "MIMOSA-TEACH-CODE",
        "YARROW-RESULTS",
        "YARROW-VIEWS-CORE",
    )


def fitting():
    rows = [r for r in table("mimosa_inputs") if r["split"] == "train"]
    check(len(rows) == 24)
    return rows


def labels_for(r):
    check(r["split"] == "train")
    f = label_file(r["book"])
    check({s["sha"] for s in table("mimosa_teaching") if s["book"] == r["book"]} == {digest(f)})
    with np.load(f) as z:
        a = z["values"]
    check(a.shape == (int(r["words"]), 2 * P) and a.dtype == np.float64 and np.isfinite(a).all())
    return a


def run(act):
    from .guten_data import catalog
    from .guten_enroll import targets as exact
    from .guten_marks import labels

    check(act in ("export", "verify"))
    lock()
    if act == "verify":
        check_seals("MIMOSA-TEACHING")
    # Read only the original fitting marks. Alignment checks compare only with the
    # fitting rows of the earlier independent lexical audit.
    truth = labels("train")
    with np.load(RESULTS / "yarrow.npz") as f:
        fit = f["split"] == "train"
        counts = f["counts"][fit]
        ids = f["order"][fit]
    records = []
    for i, (m, r) in enumerate(zip(catalog("train"), fitting(), strict=True)):
        check(r["book"] == m["book"] == str(ids[i]) and r["identity"] == m["input"])
        s, marks, task = exact(m, truth)
        data = reopen(r)
        bank = SequenceIndex(s)
        new = []
        for j, (mark, spans) in enumerate(zip(marks, task.spans, strict=True)):
            check(bool(spans) == bool(counts[i, j, 0]))
            extra = [] if spans else bank.matches(mark.target)
            if not spans:
                check(len({z[-1] for z in extra}) == counts[i, j, 3])
            new.append(extra)
        values, rows, choices = targets(data, task.spans, new)
        f = label_file(r["book"])
        check(f.exists() == (act == "verify"))
        sha = save(f, dict(values=values, choices=choices))
        if act == "verify":
            check(np.array_equal(labels_for(r), values))
        for row in rows:
            records.append(dict(book=r["book"], **row, bytes=f.stat().st_size, sha=sha))
        print(act, i + 1, r["book"], rows[0]["found"], rows[1]["found"])
    if act == "export":
        write("mimosa_teaching", records)
    check(table("mimosa_teaching") == [{k: str(v) for k, v in row.items()} for row in records])


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Verify the frozen layouts, then apply one ordered list of annotated targets per title."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_bge_place import STAGES, layout
from src.novel_control_data import TEST, TOP, check, tokenizer
from src.novel_control_grade import combine, grade
from src.novel_control_place import ARCHIVE
from src.velocity_store import check_seals

from .novel_bge_place import PIN, displays, legacy
from .novel_control_extended import panel
from .novel_control_grade import tags
from .novel_control_inputs import rows, save


def add_blocks(done, v, doc, target):
    ix = v.chosen
    y = target.block_hits(ix, doc.blocks, doc.positions)
    check(y.shape == done["limit"].shape and (y <= done["ceiling"]).all())
    n = len(ix)
    check(np.array_equal(np.diff(doc.blocks)[ix].sum(1), done["limit"][:, 0]))
    # An independent token union gives the exact same test of complete paragraphs.
    for i, ids in enumerate(ix):
        edges = doc.blocks[np.column_stack((ids, ids + 1))]

        def complete(j, edges=edges):
            lo, hi = doc.positions[j : j + 2]
            covered = np.maximum(0, np.minimum(hi, edges[:, 1]) - np.maximum(lo, edges[:, 0]))
            return covered.sum() == hi - lo

        check(y[i, 0] == sum(any(complete(j) for j in g) for g in target.groups[i]))
    done["labels"] = np.r_[done["labels"], np.array(["blocks_" + v.stage])]
    done["groups"] = np.r_[done["groups"], np.array(["blocks"])]
    for k, extra in (("hits", y), ("used", done["limit"]), ("count", np.full((n, 1), TOP))):
        x = done[k]
        done[k] = np.concatenate([x, extra.astype(x.dtype)[:, None, :]], axis=1)


def compare(a, old):
    for k, v in old.items():
        now = a[k]
        if k in ("hits", "used", "count"):
            now = now[:, :148]
        if k in ("labels", "groups"):
            now = now[:148]
        check(np.array_equal(now, v), "prior words", k)


def run(act):
    check(act in ("export", "verify", "pilot"))
    check_seals(*PIN, "NOVEL-BGE-PLACED", "NOVEL-BGE-ANALYSIS", "NOVEL-CONTROLS-PANELS")
    codec = tokenizer()
    old = legacy()
    hashes = {
        (int(r["book"]), r["schedule"]): r["signature"] for r in rows("novel_controls_bge_displays")
    }
    result = {k: [] for k in STAGES}
    for b in TEST:
        versions = list(displays(b, codec, old))
        check(tuple(v.stage for doc, v in versions) == STAGES)
        for doc, item in versions:
            check(layout(doc, item)["signature"] == hashes[b, item.stage])
        truth = tags(b, len(versions[0][0].words))
        for doc, v in versions:
            done = grade(truth, v.record, v.price)
            if v.stage not in ARCHIVE:
                add_blocks(done, v, doc, truth)
            result[v.stage].append(done)
        print(act, b, len(truth.groups), flush=True)
        if act == "pilot":
            return
    for stage in STAGES:
        data = combine(result[stage])
        check(int(data["eligible"].sum()) == 1861 and len(data["book"]) == 1953)
        if stage in ARCHIVE:
            compare(data, panel(stage))
        save(RESULTS / f"novel_controls_bge_{stage}.npz", data, act)


if __name__ == "__main__":
    run(*sys.argv[1:])

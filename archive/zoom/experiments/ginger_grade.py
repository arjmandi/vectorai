"""Replay title totals independently from full TyDi QA English transfer grading."""

import sys

import numpy as np

from src.data import RESULTS
from src.ginger import public
from src.ginger_labels import paired
from src.ginger_read import MODES
from src.ginger_stats import PARTS, compare, pack, qa_scores, restore, summary
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(action):
    check(action in ("export", "verify", "replay"))
    check_seals(
        "GINGER-PLAN",
        "GINGER-SOURCE-PLAN",
        "GINGER-DECIDE-PLAN",
        "GINGER-ASSOCIATION-PLAN",
        "GINGER-DECIDE-CODE",
        "GINGER-LOCK-PLAN",
        "GINGER-EVAL-PREDICTIONS",
        "GINGER-GRADE-CODE",
        "FENNEL-GRADE-CODE",
        "CHERVIL-DECIDE-CODE",
        "ANISE-PATH-CODE",
    )
    if action != "export":
        check_seals("GINGER-GRADED")
    f = RESULTS / "ginger_stats.npz"
    if action != "replay":
        known = pack(paired())
        if action == "export":
            save(f, known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(known[k], v) for k, v in d.items()))
    rows = {k: [] for k in ("screens", "paired", "qa", "qa_paired", "supply")}
    for part in PARTS:
        sizes, hits, display, qa, raw, opportunity = restore(d, part)
        rows["screens"].extend(summary(part, int(sizes.sum()), display, opportunity))
        rows["paired"].extend(compare(part, sizes, hits))
        for mode, meta in zip(MODES, opportunity, strict=True):
            rows["supply"].append(dict(part=part, mode=mode, titles=len(sizes), **meta))
        r, p = qa_scores(part, sizes, qa, raw)
        rows["qa"].extend(r)
        rows["qa_paired"].extend(p)
        print(part, len(sizes), flush=True)
    for k, v in rows.items():
        if action == "export":
            write("ginger_" + k, v)
        check(public(k) == [{name: str(x) for name, x in r.items()} for r in v])
    print("verified", action, {k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    run(sys.argv[1])

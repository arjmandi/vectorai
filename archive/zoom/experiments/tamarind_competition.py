"""Add 228 fitted readings to all 636 previous rank lists. Rebuild published statistics."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.tamarind_competition import NAMES, OLD, aggregate, choose, compare, students, summaries
from src.tamarind_grade import METRICS
from src.tulip import save
from src.velocity_store import check_seals

from .tamarind_read import confirm
from .tamarind_routes import lock


def capture(part):
    from src.data import squad
    from src.tamarind import read_strings
    from src.tamarind_grade import ranks
    from src.tamarind_rank import recorded
    from src.tamarind_routes import stored

    from .tamarind_grade import queue

    p = squad(part)
    check(read_strings(part) == dict(query=p.queries, doc=p.docs))
    old = ranks(recorded(part), p.labels)
    current = students(stored(part), p.labels)
    both = np.vstack([old, current])
    a = aggregate(both, p.cluster)
    if part == "check":
        i = queue(p)
        a.update({"queue_" + k: v for k, v in aggregate(both[:, i], p.cluster[i]).items()})
    return dict(names=np.array(NAMES), metrics=np.array(METRICS), **a)


def data(panel, a):
    prefix = "" if panel == "full" else "queue_"
    return {k: a[prefix + k] for k in ("n", "values", "added", "lost")}


def run(part, act):
    lock(part)
    check(act in ("export", "verify", "replay"))
    export = act == "export"
    uid = part.upper()
    check_seals(
        "TAMARIND-COMPETITION-CODE",
        "TAMARIND-COMPETITION-CORE",
        f"TAMARIND-{uid}-ROUTES",
        f"TAMARIND-{uid}-GRADE",
        f"TAMARIND-{uid}-RANK",
    )
    if not export:
        check_seals(f"TAMARIND-{uid}-COMPETITION")
    stem = "tamarind_residual_" + part
    f = RESULTS / (stem + "_articles.npz")
    check(f.exists() != export)
    if act == "replay":
        with np.load(f) as z:
            a = dict(z)
    else:
        a = capture(part)
        print(save(f, a))
    check(tuple(a["names"]) == NAMES and tuple(a["metrics"]) == METRICS)
    scores = []
    diffs = []
    with np.load(RESULTS / f"tamarind_{part}_articles.npz") as before:
        for panel in ("full",) if part == "tune" else ("full", "queue"):
            prefix = "" if panel == "full" else "queue_"
            v = data(panel, a)
            check(tuple(before[prefix + "names"]) == OLD)
            check(np.array_equal(before[prefix + "weights"], v["n"]))
            check(np.array_equal(before[prefix + "scores"], v["values"][:, : len(OLD)]))
            scores.extend(summaries(v, panel))
            if part == "tune":
                confirm("tamarind_residual_choice", choose(v), export)
            else:
                diffs.extend(compare(v, panel, table("tamarind_residual_choice")))
    confirm(stem + "_summary", scores, export)
    if diffs:
        confirm("tamarind_residual_paired", diffs, export)


if __name__ == "__main__":
    run(*sys.argv[1:])

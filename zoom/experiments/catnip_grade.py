"""Audit exposure on sealed views, or recompute claims from anonymous passage counts."""

import sys

import numpy as np

from src.catnip_display import NAMES
from src.catnip_grade import LABELS, chosen, collect, summarize, verify
from src.catnip_stats import intervals
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def emit(k, rows, action):
    name = "catnip_" + k
    if action == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", name, len(rows), flush=True)


def run(part, action):
    check(part in ("dev", "test") and action in ("export", "replay", "verify"))
    base = "CATNIP-" + part.upper()
    check_seals(
        "CATNIP-PLAN",
        "CATNIP-FIT-PLAN",
        "CATNIP-GRADE-PLAN",
        "CATNIP-SCREENS",
        "CATNIP-DISPLAY-CODE",
        "CATNIP-GRADE",
        "CATNIP-GRADE-CODE",
        base + "-VIEWS",
        "THISTLE-CORE",
        "THISTLE-TABLES",
    )
    if part == "test":
        check_seals("CATNIP-DEV-GRADED")
    if action != "export":
        check_seals(base + "-GRADED")
    path = RESULTS / ("catnip_" + part + "_passages.npz")
    if action != "replay":
        from .catnip_views import restore
        from .lilac_inputs import dataset, requests

        observed = collect(dataset(part), requests(part), restore(part))
        if action == "export":
            save(path, dict(counts=observed, policies=np.array(NAMES), fields=np.array(LABELS)))
    with np.load(path) as f:
        check(tuple(f["fields"]) == LABELS and tuple(f["policies"]) == NAMES)
        counts = f["counts"]
    if action != "replay":
        check(np.array_equal(observed, counts))
    with np.load(RESULTS / f"thistle_{part}.npz") as f:
        verify(counts, f["counts"])
    emit(part + "_summary", summarize(part, counts), action)
    if part == "dev":
        pick = chosen(counts)
        print(pick, flush=True)
        emit("choice", pick, action)
    else:
        emit("paired", intervals(counts, table("catnip_choice")), action)


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Open labels only after held choices, fits, votes and independent recalculation."""

import sys

import numpy as np

from src.clover_grade import aggregate, verify
from src.data import RESULTS
from src.guten import check
from src.lantana_grade import differences, replay
from src.lantana_options import chosen
from src.lobelia_grade import pairs
from src.palmetto_grade import BASE, crossing
from src.palmetto_options import policies as previous
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .palmetto_grade import prior as older
from .palmetto_inputs import commit


def prior():
    check_seals("PALMETTO-GRADED", "PALMETTO-GRADE-CORE", "PALMETTO-FIT-CORE")
    with np.load(RESULTS / "palmetto_passages.npz") as f:
        d = {k: f[k] for k in BASE}
    verify(d)
    return [(previous(), d), *older()]


def capture(picks):
    from .lantana_fit import opened
    from .lantana_read import metadata
    from .lilac_inputs import dataset

    z = opened("test")
    selected = chosen(picks)
    check(sorted(set(selected.values())) == list(z["focus"]))
    raw = dataset("test")
    d = aggregate(raw, z["votes"])
    d.update(pairs(raw, z["scores"]))
    d["focus"] = z["focus"]
    d["cross"] = crossing(raw, z["votes"], selected["direct"])
    masks, _, _ = metadata("test")
    n = np.asarray([[int(m).bit_count() for m in r] for r in masks])
    d["resolution"] = differences(raw, selected, z["votes"], n)
    return d


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "LANTANA-PLAN",
        "LANTANA-FIT-PLAN",
        "LANTANA-GRADE-PLAN",
        "LANTANA-CORE",
        "LANTANA-FIT-CODE",
        "LANTANA-FIT-CORE",
        "LANTANA-CHOSEN",
        "LANTANA-TEST-VOTES",
        "LANTANA-GRADE-CORE",
        "LANTANA-GRADE-CODE",
    )
    if act != "export":
        check_seals("LANTANA-GRADED")
    picks = table("lantana_choice")
    path = RESULTS / "lantana_passages.npz"
    if act != "replay":
        data = capture(picks)
        print(act, save(path, data), flush=True)
    with np.load(path) as f:
        out = replay(dict(f), prior(), picks)
    for k, v in out.items():
        commit("lantana_" + k, v, "verify" if act == "replay" else act)


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Open labels only after held choices, fits, votes and independent recalculation."""

import sys

import numpy as np

from src.clover_grade import aggregate, verify
from src.data import RESULTS
from src.guten import check
from src.lobelia_grade import pairs, policies
from src.palmetto_grade import BASE, crossing, replay
from src.palmetto_options import ENGLISH, chosen
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .lobelia_grade import canonical, historical
from .palmetto_inputs import commit


def prior():
    check_seals(
        "LOBELIA-GRADED",
        "HIBISCUS-CANONICAL-GRADED",
        "CALENDULA-GRADED",
        "BEGONIA-GRADED",
        "HIBISCUS-ARCHIVE-GRADED",
    )
    with np.load(RESULTS / "lobelia_passages.npz") as f:
        d = {k: f[k] for k in BASE}
    verify(d)
    return [(policies(ENGLISH), d), canonical(), *historical()]


def capture(picks):
    from .lilac_inputs import dataset
    from .palmetto_fit import opened

    z = opened("test")
    selected = chosen(picks)
    check(sorted(set(selected.values())) == list(z["focus"]))
    raw = dataset("test")
    d = aggregate(raw, z["votes"])
    d.update(pairs(raw, z["scores"]))
    d["focus"] = z["focus"]
    d["cross"] = crossing(raw, z["votes"], selected["direct"])
    return d


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "PALMETTO-PLAN",
        "PALMETTO-FIT-PLAN",
        "PALMETTO-GRADE-PLAN",
        "PALMETTO-CORE",
        "PALMETTO-FIT-CODE",
        "PALMETTO-FIT-CORE",
        "PALMETTO-CHOSEN",
        "PALMETTO-TEST-VOTES",
        "PALMETTO-GRADE-CORE",
        "PALMETTO-GRADE-CODE",
    )
    if act != "export":
        check_seals("PALMETTO-GRADED")
    picks = table("palmetto_choice")
    path = RESULTS / "palmetto_passages.npz"
    if act != "replay":
        data = capture(picks)
        print(act, save(path, data), flush=True)
    with np.load(path) as f:
        out = replay(dict(f), prior(), picks)
    for k, v in out.items():
        commit("palmetto_" + k, v, "verify" if act == "replay" else act)


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Reference-only comparisons and unrestricted paired resampling by passage."""

import sys

import numpy as np

from src.balsam import MODES
from src.balsam_grade import STATUS, TRANSITIONS, capture, effects, results, verify
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "BALSAM-PLAN",
        "BALSAM-CORE",
        "BALSAM-FIT-CODE",
        "BALSAM-SELECTED",
        "BALSAM-OBSERVED",
        "BALSAM-GRADE-CODE",
        "HIBISCUS-ARCHIVE-GRADED",
        "EDELWEISS-COUNT",
    )
    if act != "export":
        check_seals("BALSAM-GRADED")
    path = RESULTS / "balsam_passages.npz"
    picks = table("balsam_picks")
    if act != "replay":
        from .balsam_fit import read
        from .lilac_inputs import dataset

        check(act == "export" or path.exists())
        z = capture(dataset("test"), read(), picks)
        print("requests", act, save(path, z), flush=True)
    with np.load(path) as a:
        d = dict(a)
    with np.load(RESULTS / "hibiscus_archive_passages.npz") as prior:
        verify(d, dict(prior), picks)
    rows, summary, cross = results(d, picks)
    move = []
    for i, k in enumerate(MODES):
        for j, t in enumerate(TRANSITIONS):
            a = d["transitions"][i, j]
            move.append(
                dict(
                    mode=k,
                    transition=t,
                    n=int(a[:6].sum()),
                    **dict(zip(STATUS, map(int, a), strict=True)),
                )
            )
    out = dict(paired=rows, settings=summary, cross=cross, transitions=move, effects=effects(d))
    for k, data in out.items():
        name = "balsam_" + k
        if act == "export":
            write(name, data)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in data])
        print(act, name, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

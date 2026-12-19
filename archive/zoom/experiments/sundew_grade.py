"""Independent article reallocation. The public replay uses only numerical summary draws."""

import sys

import numpy as np

from src import nectarine, pansy
from src.data import RESULTS
from src.guten import check
from src.pansy_grade import Study
from src.sumac_data import table
from src.sundew_grade import assignments, summarize
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .guava import prior
from .mint_grade import fixed_panel, prepare
from .pansy_grade import reopen as previous
from .sundew_price import reopen


def run(stage, action):
    check(stage in pansy.STAGES and action in ("export", "verify", "replay"))
    uid = stage.upper()
    check_seals(
        "SUNDEW-PLAN",
        "SUNDEW-PRICING",
        "SUNDEW-PRICE-CODE",
        "SUNDEW-JOINT",
        "SUNDEW-GRADE-CODE",
        "PANSY-" + uid + "-GRADED",
        "PANSY-GRADE-CORE",
        "PANSY-GRADE-CODE",
        "MINT-" + uid + "-GRADED",
    )
    if action != "export":
        check_seals("SUNDEW-" + uid + "-GRADED")
    r = reopen(stage)
    filename = "sundew_" + stage + "_"
    path = RESULTS / (filename + "replay.npz")
    if action != "replay":
        first = prior(stage)
        before = prepare(stage, first["limit"])
        study = Study.make(
            before, pansy.reopen(stage, "opening")["offers"], nectarine.reopen(stage)
        )
        w, counts, panel, anchor, prices = fixed_panel(stage, before, first["fixed"])
        check(np.array_equal(counts, r["counts"]))
        check(
            table("mint_" + stage + "_costs")
            == [{k: str(v) for k, v in row.items()} for row in prices]
        )
        d = assignments(study, previous(stage), w, counts, panel, anchor)
        check(action == "export" or path.exists())
        save(path, d)
    with np.load(path) as f:
        d = dict(f)
    events, curves = summarize(stage, r, d, table("pansy_" + stage + "_paired"))
    for name, rows in (("joint", events), ("intervals", curves)):
        key = filename + name
        if action == "export":
            write(key, rows)
        check(table(key) == [{k: str(q.get(k, "")) for k in rows[0]} for q in rows])
        print(stage, action, name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

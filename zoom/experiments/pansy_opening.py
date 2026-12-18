"""Lock first bids before observing grades or paid responses on either queue."""

import sys

import numpy as np

from src import lychee, nectarine, pansy
from src.guten import check
from src.pansy_rules import opening
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def run(stage, action):
    check(stage in pansy.STAGES and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "PANSY-PLAN",
        "PANSY-FIT-PLAN",
        "PANSY-RULES-PLAN",
        "PANSY-CORE",
        "PANSY-CALIBRATION",
        "PANSY-OFFERS",
        "PANSY-OPEN-CODE",
        "LYCHEE-" + uid + "-BIDS",
        "NECTARINE-CORE",
    )
    if action == "verify":
        check_seals("PANSY-" + uid + "-OPENING")
    item = nectarine.reopen(stage)
    p = pansy.reopen(stage, "prediction")
    file = lychee.path(stage)
    check({t["sha"] for t in table("lychee_" + stage + "_bids")} == {digest(file)})
    with np.load(file) as a:
        first = a["first"]
    out, records = opening(item, p, first)
    name = "pansy_" + stage + "_opening"
    target = pansy.path(stage, "opening")
    check(action == "export" or target.exists())
    sha = save(target, dict(offers=out))
    rows = [dict(stage=stage, **t, sha=sha) for t in records]
    if action == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    print(stage, action, sha, out.shape, max(t["old_error"] for t in records), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

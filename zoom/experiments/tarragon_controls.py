"""Supply each of the 180 planning controls with precisely the adapted observations."""

import sys

from src.borage import from_file, requests, thresholds
from src.guten import check
from src.velocity_store import check_seals

from .anise_choose import compute
from .common import write
from .fennel_choose import accepted, from_saved, public

STEM = "tarragon_control"


def run(which, action):
    check(which in ("val", "eval") and action in ("export", "verify"))
    check_seals(
        "TARRAGON-PLACE-PLAN",
        "TARRAGON-CONTROLS-PLAN",
        "TARRAGON-CONTROL-CODE",
        "ANISE-PATH-CODE",
        "FENNEL-CHOOSE-CODE",
        "FENNEL-CORE",
        "BORAGE-SCORE-CODE",
        "BORAGE-VAL-QA",
        "BORAGE-" + which.upper() + "-VIEWS",
        "BORAGE-" + which.upper() + "-CHOICES",
    )
    if action == "verify":
        check_seals("TARRAGON-CONTROL-" + which.upper())
    d = from_file(which)
    meta, rows = compute(
        which, requests(which), from_saved(which, "borage"), d, accepted(d, thresholds()), STEM
    )
    for k, data in (("paths", [meta]), ("utility", rows)):
        name = STEM + "_" + which + "_" + k
        if action == "export":
            write(name, data)
        check(public(name) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", which, action, meta)


if __name__ == "__main__":
    run(*sys.argv[1:])

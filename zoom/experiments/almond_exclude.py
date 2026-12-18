"""Only membership hashes of previous inputs are carried to new training."""

import csv
import sys

import orjson

from src.almond import HOME, LINK, SETS, exclusions, prior, sources
from src.data import RESULTS
from src.guten import check
from src.tulip import digest
from src.velocity_store import check_seals

from .caraway_inputs import old
from .common import write


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "ALMOND-PLAN", "ALMOND-PANEL", "CARAWAY-SOURCES", "CUMIN-INPUTS", "CUMIN-INPUT-CODE"
    )
    HOME.mkdir(exist_ok=True, parents=True)
    if action == "verify":
        check_seals("ALMOND-EXCLUDED")
    src = sources()
    d = prior(old())
    body = orjson.dumps({k: sorted(d[k]) for k in SETS})
    if not LINK.exists() and action == "export":
        with LINK.open("xb") as f:
            f.write(body)
    check(LINK.read_bytes() == body and d == exclusions())
    row = dict(
        shards=len(src),
        volume=sum(v[0] for v in src.values()),
        **{k: len(d[k]) for k in SETS},
        sha=digest(LINK),
    )
    if action == "export":
        write("almond_exclusions", [row])
    with (RESULTS / "almond_exclusions.csv").open() as f:
        check(list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()}])
    print("verified", action, row, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

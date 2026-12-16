"""Train only from the previously frozen training questions."""

import csv

from src.beacon_panel import development
from src.beacon_record import digest
from src.canopy import require
from src.canopy_fit import HOME, Reader, fit
from src.data import RESULTS
from src.velocity_store import check_seals

from .beacon_select import frozen
from .common import write


def recover():
    with (RESULTS / "canopy_fit.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 8 and all(v["inventory"] == digest(HOME / "models.json") for v in rows),
        "Wrong models",
    )
    return Reader(frozen().trees["source"])


def main():
    check_seals(
        "BEACON-FIT",
        "BEACON-SELECT",
        "BEACON-FIT-CODE",
        "CANOPY-PLAN",
        "CANOPY-CORE-CODE",
        "CANOPY-FIT-CODE",
    )
    y, raw, grades, source, _ = development("tune")
    require(len(source) == 3072, "Wrong training archive")
    log = fit(y, raw, grades, source)
    sha = digest(HOME / "models.json")
    write("canopy_fit", [dict(item, inventory=sha) for item in log])
    q = {k: v[:41] for k, v in y.items()}
    est = recover()(q, 16)
    print(
        "verified",
        len(log),
        "models",
        len(est.source),
        "predictions",
        sum(row["bytes"] for row in log),
        "bytes excluding the old source model",
    )


if __name__ == "__main__":
    main()

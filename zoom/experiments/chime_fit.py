"""Build the two single-observation classifiers on the 3,072 training questions only."""

import csv

from src.beacon import require
from src.beacon_panel import development
from src.beacon_record import digest
from src.chime_fit import HOME, Chance, fit
from src.data import RESULTS
from src.velocity_store import check_seals

from .common import write


def recover():
    with (RESULTS / "chime_fit.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 2 and all(r["inventory"] == digest(HOME / "inventory.json") for r in rows),
        "Clock inventory mismatch",
    )
    return Chance()


def main():
    check_seals("CHIME-PLAN", "CHIME-FIT-CODE", "BEACON-FIT", "LANTERN-FIT")
    y, raw, _, source, _ = development("tune")
    require(len(source) == 3072, "Training set mismatch")
    output = fit(y, raw, source)
    checksum = digest(HOME / "inventory.json")
    write("chime_fit", [dict(row, inventory=checksum) for row in output])
    recover()
    print("verified", len(output), "classifiers")


if __name__ == "__main__":
    main()

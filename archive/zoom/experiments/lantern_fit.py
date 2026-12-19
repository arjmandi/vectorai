"""Fit and check the response models on the 3,072 training requests."""

import csv

from src.beacon import require
from src.beacon_panel import development
from src.beacon_record import digest
from src.data import RESULTS
from src.lantern_fit import HOME, TASKS, Response, fit
from src.velocity_store import check_seals

from .common import write


def recover():
    with (RESULTS / "lantern_fit.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 2 and all(r["inventory"] == digest(HOME / "manifest.json") for r in rows),
        "Wrong receipt",
    )
    return Response()


def main():
    check_seals("BEACON-FIT", "BEACON-SELECT", "LANTERN-PLAN", "LANTERN-FIT-CODE")
    y, raw, _, source, _ = development("tune")
    require(len(source) == 3072, "Wrong training size")
    output = fit(y, raw, source)
    checksum = digest(HOME / "manifest.json")
    write("lantern_fit", [dict(row, inventory=checksum) for row in output])
    reader = recover()
    for key in TASKS:
        z = reader.predict({k: v[:99] for k, v in y.items()}, key, batch=32)
        print(key, z.shape, z.min(), z.max())


if __name__ == "__main__":
    main()

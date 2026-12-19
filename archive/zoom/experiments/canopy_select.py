"""Freeze the purchase policy on 3,072 prior selection requests."""

import csv
import gzip
import io
import json

import numpy as np

from src.beacon_panel import build, development
from src.canopy import require
from src.canopy_use import FAMILIES, choose, evaluate, menu, restore, solve
from src.data import OUT, RESULTS
from src.velocity_store import check_seals

from .canopy_fit import recover
from .common import write


def verify(ledger, y, forecast, selected):
    settings = [v for tag, v in restore(selected)]
    masks = solve(y, forecast, settings, batch=97)
    inspected = list(evaluate(ledger, settings, masks))
    for old, new in zip(selected, inspected, strict=True):
        for k, v in new.items():
            ok = np.isclose(v, old[k], atol=1e-12, rtol=0) if isinstance(v, float) else v == old[k]
            require(ok, "Changed decision on reloading")


def main():
    check_seals(
        "BEACON-FIT",
        "BEACON-SELECT",
        "CANOPY-PLAN",
        "CANOPY-CORE-CODE",
        "CANOPY-FIT-CODE",
        "CANOPY-FIT",
        "CANOPY-SELECT-CODE",
    )
    values = development("check")
    y = values[0]
    ledger = build(*values)
    require(ledger.n == 3072, "Wrong selection sample")
    forecast = recover()(y)
    settings = [s for key in FAMILIES for s in menu(key)]
    masks = solve(y, forecast, settings)
    stats = list(evaluate(ledger, settings, masks))
    require(len(stats) == len(settings), "Missing choices")
    selected = list(choose(stats))
    verify(ledger, y, forecast, selected)
    file = RESULTS / "canopy_search.csv.gz"
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    write("canopy_selection", selected)
    path = OUT / "canopy-settings.json"
    path.write_text(json.dumps(selected, sort_keys=True, indent=2) + "\n")
    require(json.loads(path.read_text()) == selected, "Selection changed on saving")
    for v in selected:
        if v["tag"] == "target":
            print(v["family"], v["reads"], v["worst"], v["met"])
    print("verified", len(selected), "selections out of", len(stats))


if __name__ == "__main__":
    main()

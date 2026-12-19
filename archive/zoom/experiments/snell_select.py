"""All price selections take place on the separate design split."""

import csv
import gzip
import io
import json

from src.beacon_panel import build, development
from src.data import OUT, RESULTS
from src.snell import require
from src.snell_data import NAMES, PREMIUM, Inputs
from src.snell_policy import choose, fallback, grid, labels, offline, verify
from src.velocity_store import check_seals

from .common import write
from .snell_fit import models


def rules():
    return labels(json.loads((OUT / "snell-settings.json").read_text()))


def main():
    check_seals(
        "BEACON-PANEL",
        "BEACON-TEST",
        "FUSION-CORE-CODE",
        "FUSION-SELECT-CODE",
        "SNELL-PLAN",
        "SNELL-CORE-CODE",
        "SNELL-FIT-CODE",
        "SNELL-FIT",
        "SNELL-SELECT-CODE",
    )
    items = development("check")
    ledger = build(*items)
    require(ledger.n == 3072, "Wrong design set")
    view = Inputs(items[0])
    x = view.replay(items[1])
    fitted = models()
    chosen = []
    count = 0
    file = RESULTS / "snell_search.csv.gz"
    with (
        gzip.GzipFile(filename=str(file), mode="wb", mtime=0, compresslevel=5) as f,
        io.TextIOWrapper(f) as stream,
    ):
        writer = None
        for name in NAMES:
            rows = []
            for level in range(len(PREMIUM)):
                z = offline(x, fitted, (name, level))
                rows.extend(grid(view, ledger, name, level, z))
            rows.extend(fallback(view, ledger, name))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            count += len(rows)
            writer.writerows(rows)
            leaders = list(choose(rows, name))
            chosen.extend(leaders)
            print(
                name,
                len(rows),
                [(r["reads"], r["worst"]) for r in leaders if r["tag"] == "target"],
                flush=True,
            )
    verify(view, items[1], ledger, fitted, chosen)
    write("snell_selection", chosen)
    (OUT / "snell-settings.json").write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    require(rules() == labels(chosen), "Reloaded decisions changed")
    print("verified", len(chosen), "choices from", count, "grid settings")


if __name__ == "__main__":
    main()

"""Select the operating point on the fixed 3,072-question design set."""

import csv
import gzip
import io
import json

from src.beacon_field import PRICES
from src.beacon_panel import build, development
from src.data import OUT, RESULTS
from src.reserve import NAMES
from src.reserve_policy import register, search, verify
from src.snell import require
from src.snell_data import PREMIUM, Inputs
from src.snell_policy import offline
from src.velocity_store import check_seals

from .common import write
from .reserve_fit import models


def rules():
    return register(json.loads((OUT / "reserve-settings.json").read_text()))


def main():
    check_seals(
        "SNELL-PLAN",
        "SNELL-CORE-CODE",
        "SNELL-FIT-CODE",
        "SNELL-SELECT-CODE",
        "RESERVE-PLAN",
        "RESERVE-CORE-CODE",
        "RESERVE-FIT-CODE",
        "RESERVE-FIT",
        "RESERVE-SELECT-CODE",
    )
    items = development("check")
    ledger = build(*items)
    require(ledger.n == 3072, "Changed design split")
    view = Inputs(items[0])
    x = view.replay(items[1])
    fitted = models()
    chosen = []
    count = 0
    file = RESULTS / "reserve_search.csv.gz"
    with (
        gzip.GzipFile(filename=str(file), mode="wb", mtime=0, compresslevel=5) as f,
        io.TextIOWrapper(f) as stream,
    ):
        writer = None
        for name in NAMES:
            table = (offline(x, fitted, (name, level)) for level in range(len(PREMIUM)))
            rows, picks = search(view, ledger, name, table, PRICES)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            count += len(rows)
            writer.writerows(rows)
            chosen.extend(picks)
            print(
                name,
                len(rows),
                [(r["reads"], r["worst"]) for r in picks if r["tag"] == "target"],
                flush=True,
            )
            del rows
    verify(view, items[1], ledger, fitted, chosen)
    write("reserve_selection", chosen)
    (OUT / "reserve-settings.json").write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    require(rules() == register(chosen), "Changed reserve settings")
    print("verified", len(chosen), "choices from", count, "grid settings")


if __name__ == "__main__":
    main()

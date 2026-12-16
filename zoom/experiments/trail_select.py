"""Compare sequential rules on the locked 3,072-request design sample."""

import csv
import gzip
import io
import json
from time import perf_counter

from src.beacon import require
from src.beacon_panel import build, development
from src.beacon_search import leaders
from src.data import OUT, RESULTS
from src.trail_policy import FAMILIES, grid, labels, laws, signals, verify
from src.velocity_store import check_seals

from .beacon_select import frozen
from .common import write
from .lantern_fit import recover


def main():
    check_seals(
        "BEACON-FIT",
        "LANTERN-FIT",
        "LANTERN-SELECT",
        "LANTERN-TEST",
        "TRAIL-PLAN",
        "TRAIL-CORE-CODE",
        "TRAIL-SELECT-CODE",
    )
    args = development("check")
    y, raw, _, source, _ = args
    ledger = build(*args)
    require(ledger.n == 3072, "Wrong sample")
    est = frozen()(y)
    models = laws(est, recover(), y)
    outcomes = signals(y, raw, source)
    file = RESULTS / "trail_search.csv.gz"
    chosen = []
    count = 0
    start = perf_counter()
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = None
        for key in FAMILIES:
            stats = list(grid(est, models, ledger, outcomes, key))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=stats[0].keys())
                writer.writeheader()
            writer.writerows(stats)
            solved = list(leaders(stats))
            chosen.extend(solved)
            count += len(stats)
            v = solved[0]
            print(
                key,
                v["reads"],
                v["worst"],
                v["visits"],
                round(perf_counter() - start, 1),
                flush=True,
            )
    verify(y, raw, est, models, ledger, outcomes, chosen)
    write("trail_selection", chosen)
    saved = OUT / "trail-settings.json"
    saved.write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    require(labels(json.loads(saved.read_text())) == labels(chosen), "Saved rules changed")
    print("verified", len(chosen), "policies from", count, "rules including ideal disclosures")


if __name__ == "__main__":
    main()

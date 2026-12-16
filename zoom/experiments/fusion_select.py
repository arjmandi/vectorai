"""Paired prices on the design questions, with a separate callback replay of every winner."""

import csv
import gzip
import io
import json
from itertools import product
from time import perf_counter

from src.beacon import require
from src.beacon_panel import build, development
from src.chime_fit import NAMES, Observation
from src.data import OUT, RESULTS
from src.fusion import TARGETS
from src.fusion_policy import choose, direct, grid, labels, verify
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .lantern_fit import recover as previous


def main():
    check_seals(
        "CHIME-FIT",
        "CHIME-FIT-CODE",
        "BEACON-FIT",
        "LANTERN-FIT",
        "TRAIL-SELECT-CODE",
        "FUSION-PLAN",
        "FUSION-CORE-CODE",
        "FUSION-SELECT-CODE",
    )
    values = development("check")
    y, raw = values[:2]
    ledger = build(*values)
    require(ledger.n == 3072, "Missing price questions")
    est = frozen()(y)
    view = Observation(y, laws(est, previous(), y), recover())
    q = direct(view, raw)
    selected = []
    output = RESULTS / "fusion_search.csv.gz"
    start = perf_counter()
    count = 0
    with (
        gzip.GzipFile(filename=str(output), mode="wb", mtime=0, compresslevel=5) as f,
        io.TextIOWrapper(f) as stream,
    ):
        writer = None
        for name, method in product(NAMES, TARGETS):
            rows = list(grid(est, q, ledger, name, method))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            choices = list(choose(rows))
            selected.extend(choices)
            del rows
            print(
                name,
                method,
                [(r["reads"], r["worst"]) for r in choices if r["tag"] == "target"],
                round(perf_counter() - start, 2),
                flush=True,
            )
    verify(est, view, raw, ledger, selected)
    write("fusion_selection", selected)
    dest = OUT / "fusion-settings.json"
    dest.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    require(labels(json.loads(dest.read_text())) == labels(selected), "Unknown settings")
    print("verified", len(selected), "selected policies from", count, "grid choices")


if __name__ == "__main__":
    main()

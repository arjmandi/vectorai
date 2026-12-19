"""Evaluate the predeclared restricted price grids on previous selection questions."""

import csv
import gzip
import io
import json
from time import perf_counter

from src.beacon import require
from src.beacon_panel import build, development
from src.chime_fit import LEVELS, NAMES, Observation, calibration, truth
from src.chime_policy import SELECT, choose, configurations, grid, verify
from src.data import OUT, RESULTS
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .lantern_fit import recover as previous


def main():
    check_seals(
        "CHIME-PLAN",
        "CHIME-CORE-CODE",
        "CHIME-FIT-CODE",
        "CHIME-FIT",
        "CHIME-SELECT-CODE",
        "PRISM-DESIGN-CODE",
        "BEACON-FIT",
        "TRAIL-SELECT-CODE",
        "LANTERN-FIT",
    )
    inputs = development("check")
    y, raw, _, source, _ = inputs
    ledger = build(*inputs)
    require(ledger.n == 3072, "Wrong design set")
    est = frozen()(y)
    view = Observation(y, laws(est, previous(), y), recover())
    actual = truth(y, raw, source)
    data, clocks = [], {}
    for name in NAMES:
        for h in LEVELS:
            t = view.replay(name, h, raw)
            data.append(calibration(actual[name], name, h, getattr(est, name), t))
            if h == "direct":
                clocks[name] = t
    write("chime_design", data)
    selected = []
    output = RESULTS / "chime_search.csv.gz"
    start = perf_counter()
    count = 0
    with (
        gzip.GzipFile(filename=str(output), mode="wb", mtime=0) as f,
        io.TextIOWrapper(f) as stream,
    ):
        writer = None
        for key in SELECT:
            rows = list(grid(est, clocks, ledger, key))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            decision = choose(rows)
            selected.extend(decision)
            print(
                key,
                decision[0]["reads"],
                decision[0]["worst"],
                round(perf_counter() - start, 2),
                flush=True,
            )
    verify(est, view, raw, clocks, ledger, selected)
    write("chime_selection", selected)
    dest = OUT / "chime-settings.json"
    dest.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    require(
        configurations(json.loads(dest.read_text())) == configurations(selected), "Different rules"
    )
    print("verified", len(selected), "selected settings from", count, "grid choices")


if __name__ == "__main__":
    main()

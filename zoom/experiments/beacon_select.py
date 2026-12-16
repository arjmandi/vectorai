"""Select the reader controls before opening any panel outputs."""

import csv
import gzip
import io
import json

import numpy as np

from src.beacon import require
from src.beacon_model import HOME, Model
from src.beacon_panel import build, development, result_table
from src.beacon_record import digest
from src.beacon_search import MODES, controls, grid, leaders, plan, serve
from src.data import OUT, RESULTS
from src.velocity_store import check_seals

from .common import write


def frozen():
    with (RESULTS / "beacon_fit.csv").open() as f:
        meta = list(csv.DictReader(f))
    require(
        len(meta) == 4 and all(z["inventory_sha"] == digest(HOME / "models.json") for z in meta),
        "Wrong models",
    )
    return Model()


def main():
    check_seals(
        "BEACON-PLAN", "BEACON-FIT-PLAN", "BEACON-FIT-CODE", "BEACON-FIT", "BEACON-SELECT-CODE"
    )
    values = development("check")
    y = values[0]
    ledger = build(*values)
    require(ledger.n == 3072, "Wrong selection sample")
    forecast = frozen()(y)
    selected = []
    target = RESULTS / "beacon_search.csv.gz"
    with (
        gzip.GzipFile(filename=str(target), mode="wb", mtime=0) as f,
        io.TextIOWrapper(f) as stream,
    ):
        writer = None
        for key in MODES:
            scores = list(grid(ledger, forecast, key))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
                writer.writeheader()
            writer.writerows(scores)
            choices = list(leaders(scores))
            selected.extend(choices)
            t = choices[0]
            print(key, len(scores), round(t["reads"], 5), round(t["worst"], 6), flush=True)
    validated = plan(selected)
    for row, (tag, rule) in zip(selected, validated, strict=True):
        require(tag == row["tag"], "Order or category mismatch")
        masks = serve(rule, y, forecast)
        replay = result_table(ledger, masks[None, :])
        for k, r in replay.items():
            require(np.isclose(r[0], row[k], atol=1e-12, rtol=0), "Decision replay error")
    rules = controls()
    stats = result_table(ledger, np.stack([serve(s, y, forecast) for s in rules]))
    write(
        "beacon_controls",
        [dict(**s.json(), **{k: v[j] for k, v in stats.items()}) for j, s in enumerate(rules)],
    )
    write("beacon_selection", selected)
    (OUT / "beacon-settings.json").write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    print("verified", len(selected), "selections and", len(rules), "static or gap controls")


if __name__ == "__main__":
    main()

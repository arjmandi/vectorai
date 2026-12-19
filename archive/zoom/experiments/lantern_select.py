"""Choose on previous selection questions and verify each decision through the paid interface."""

import csv
import gzip
import io
import json

from src.beacon import require
from src.beacon_panel import build, development
from src.beacon_search import leaders
from src.data import OUT, RESULTS
from src.lantern_search import check_selection, grid
from src.lantern_stage import FAMILIES_ALL, labels, responses
from src.velocity_store import check_seals

from .beacon_select import frozen
from .common import write
from .lantern_fit import recover


def compare(selected):
    records = json.loads((OUT / "beacon-settings.json").read_text())
    ref = {(v["family"], v["tag"]): v for v in records}
    checks = 0
    for v in selected:
        k = v["family"]
        if not k.endswith("_blank"):
            continue
        name = k.split("_")[0]
        old = ref["subset" if name == "winner" else name, v["tag"]]
        for c in (
            "reads",
            "tokens",
            "f1_delta",
            "source_delta",
            "late_delta",
            "hard_delta",
            "late",
            "hard",
            "step",
            "full",
            "met",
        ):
            require(v[c] == old[c], "Changed no-information control " + c)
        checks += 1
    require(checks == 18, "Missing no-information replays")


def main():
    check_seals(
        "BEACON-SELECT",
        "BEACON-FIT",
        "LANTERN-PLAN",
        "LANTERN-FIT-CODE",
        "LANTERN-FIT",
        "LANTERN-DECISION-CODE",
    )
    args = development("check")
    y, raw = args[:2]
    ledger = build(*args)
    require(ledger.n == 3072, "Changed selection archive")
    est = frozen()(y)
    predictions = responses(recover(), y)
    file = RESULTS / "lantern_search.csv.gz"
    choices = []
    count = 0
    with gzip.GzipFile(filename=str(file), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = None
        for key in FAMILIES_ALL:
            rows = list(grid(y, est, predictions, ledger, raw, key))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            a = list(leaders(rows))
            choices.extend(a)
            print(key, len(rows), a[0]["reads"], a[0]["worst"], a[0]["met"], flush=True)
    compare(choices)
    rules = labels(choices)
    check_selection(y, est, predictions, rules, choices, ledger, raw)
    write("lantern_selection", choices)
    path = OUT / "lantern-settings.json"
    path.write_text(json.dumps(choices, indent=2, sort_keys=True) + "\n")
    require(labels(json.loads(path.read_text())) == rules, "Settings changed")
    print("verified", len(choices), "of", count, "rules and all 18 no-information selections")


if __name__ == "__main__":
    main()

"""Replay each sealed receipt and publish integer sums by anonymous article, or regrade those sums."""

import csv
import sys

import numpy as np

from src.beacon import require, visible_only
from src.data import OUT, RESULTS
from src.iris_grade import NAMES, records, study
from src.velocity_store import check_seals

from .common import write
from .iris_service import HOME, PANELS, digest
from .nearby_data import BANK
from .value_data import get

TOTALS = OUT / "iris-totals.npz"


def table(stem):
    with (RESULTS / f"iris_{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def export():
    stats = {x["panel"]: x for x in table("service")}
    out = {}
    for panel in PANELS:
        with np.load(HOME / (panel + ".npz")) as receipt:
            rank, a, bounds, cost = [receipt[k] for k in ("ranking", "actions", "spans", "fees")]
            require(digest(rank, a, bounds, cost) == stats[panel]["orders"], "New purchase")
        y, pairs, g = get(panel)
        i = np.arange(len(rank[2]))
        j = rank[2, :, 0]
        require(np.array_equal(cost, pairs[i, j, :, 6]), "Changed receipt prices")
        for m, width in enumerate((64, 96, 128)):
            with np.load(BANK / f"crop_main_{panel}_w{width}.npz") as r:
                require(
                    np.array_equal(r["rows"], y["rows"])
                    and np.array_equal(bounds[:, m], r["origins"][i, j]),
                    "Different input",
                )
        out[panel] = records(visible_only(y), rank, a, pairs, g)
        print(panel, out[panel].shape, flush=True)
    np.savez_compressed(TOTALS, **out)


def cells(a, b):
    if isinstance(b, str):
        return a == b
    return np.isclose(float(a), b, rtol=0, atol=2e-12)


def analyze(verify):
    summary, frontier, pairs = [], [], []
    actions = {
        (k["panel"], k["method"] + "_" + k["quota"]): int(k["billed"]) for k in table("actions")
    }
    with np.load(TOTALS) as f:
        require(tuple(f) == PANELS, "Order changed")
        for panel in PANELS:
            r, s, t = study(panel, f[panel])
            for name, data in zip(NAMES, r, strict=True):
                if (panel, name) in actions:
                    require(
                        round(data["n"] * data["tokens"]) == actions[panel, name], "Lost payment"
                    )
            summary.extend(r)
            frontier.extend(s)
            pairs.extend(t)
            print(panel, len(r), len(t), flush=True)
    for name, data in zip(
        ("summary", "frontier", "paired"), (summary, frontier, pairs), strict=True
    ):
        if not verify:
            write("iris_" + name, data)
        else:
            for a, b in zip(table(name), data, strict=True):
                require(
                    set(a) == set(b) and all(cells(a[k], v) for k, v in b.items()), "Changed grade"
                )


def run():
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    check_seals(
        "MARGIN-FIT",
        "MARGIN-FIT-CODE",
        "IRIS-PLAN",
        "IRIS-SERVICE-CODE",
        "IRIS-SERVICE",
        "IRIS-GRADE-CODE",
    )
    verify = bool(sys.argv[1:])
    if verify:
        check_seals("IRIS-GRADE")
    else:
        export()
    analyze(verify)


if __name__ == "__main__":
    run()

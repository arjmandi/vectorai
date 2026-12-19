"""Open the references only after verifying the full set of quotation receipts."""

import sys
from collections import defaultdict

import numpy as np

from src.beacon import locate, require
from src.beacon_record import PANELS as ORIGINAL
from src.data import squad
from src.junction_grade import METHODS, confirm, rows, summarize
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .feather_grade import audit, evaluate, points
from .observation_log import archive
from .reader_replay import compare, load, records


def public():
    check_seals(
        "JUNCTION-PLAN",
        "JUNCTION-READ-PLAN",
        "JUNCTION-GRADE-CODE",
        "JUNCTION-GRADES",
        "FEATHER-RESULTS",
    )
    results, paired = summarize(load("junction"))
    confirm(results, records("feather_answers"))
    compare(records("junction_answers"), results)
    compare(records("junction_differences"), paired)
    print("verified", len(results), len(paired), flush=True)


def inspect(panel, receipt):
    from .junction_read import HOME, READERS, file_digest, valid

    earlier = next(r for r in records("feather_openings") if r["panel"] == panel)
    y, index, ids, ptr, slots, heads = audit(panel, earlier)
    j = locate(y)
    path = HOME / (panel + "-read.npz")
    require(
        int(receipt["n"]) == len(j) == PANELS[panel]
        and path.stat().st_size == int(receipt["size"])
        and file_digest(path) == receipt["sha"],
        "Changed forecast",
    )
    with np.load(path) as f:
        require(
            set(f.files) == {"rows", "ids", "opening", *READERS}
            and np.array_equal(f["rows"], index)
            and np.array_equal(f["ids"], ids)
            and np.array_equal(f["opening"], j),
            "Altered panel or address",
        )
        table = {k: f[k] for k in READERS}
    table.update(path=heads["equilibrium"], step=heads["step"], main=heads["main"])
    require(tuple(table) == METHODS, "Incomplete proposals")
    coords = {}
    for k, t in table.items():
        valid(t, y["lengths"][np.arange(len(j)), j] if t.ndim == 2 else y["lengths"])
        coords[k] = points(ids, ptr, slots, t, j)
    return ids, index, coords


def main():
    from .recovery_panels import read

    check_seals(
        "JUNCTION-READ-PLAN",
        "JUNCTION-READ-CODE",
        "JUNCTION-READ",
        "JUNCTION-GRADE-CODE",
        "JUNCTION-FIT",
        "FEATHER-QUOTE",
        "FEATHER-TEST",
        "FEATHER-RESULTS",
    )
    bundle = records("junction_preparation")
    require(tuple(r["panel"] for r in bundle) == tuple(PANELS), "Missing forecasts")
    previous = {t["panel"]: inspect(t["panel"], t) for t in bundle}
    print("verified positions", tuple(previous), flush=True)
    prior = iter(read())
    data_by_reader = defaultdict(list)
    for panel, (ids, index, coords) in previous.items():
        if panel in ORIGINAL:
            key, data = next(prior)
            require(key == panel, "Changed article order")
        else:
            data = squad(panel)
        quotes = {k: evaluate(data, index, ids, pt) for k, pt in coords.items()}
        for k, r in rows(panel, data.cluster[index], quotes).items():
            data_by_reader[k].extend(r)
        print("graded", panel, len(index), flush=True)
    results, paired = summarize(archive("junction", data_by_reader))
    confirm(results, records("feather_answers"))
    write("junction_answers", results)
    write("junction_differences", paired)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    public() if len(sys.argv) > 1 else main()

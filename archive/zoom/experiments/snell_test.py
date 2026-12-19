"""Grade a fixed set of purchase commitments and report the entire price response."""

import csv
import gzip
import io

from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.data import RESULTS
from src.snell import require
from src.snell_data import Inputs
from src.snell_grade import REFERENCES, commit, confirm, queue, verify_prices, verify_receipts
from src.velocity_store import check_seals

from .beacon_grade import observed, predictions, single
from .common import write
from .observation_log import Articles
from .observation_log import rerun as check
from .reader_replay import records
from .snell_fit import models
from .snell_select import rules


def public(stem, jobs, refs, order):
    n = check(stem, refs, order)
    n += verify_receipts(records(stem + "_actions"), records(stem + "_summary"), jobs)
    with gzip.open(RESULTS / (stem + "_prices.csv.gz"), "rt") as f:
        n += verify_prices(records(stem + "_area"), list(csv.DictReader(f)))
    print("verified", n, "public rows and receipt checks")
    return n


def rerun():
    jobs = rules()
    return public("snell", jobs, REFERENCES, queue(jobs))


def inputs(panel):
    row = single(panel)
    y = observed(panel, row)
    return Inputs(y), predictions(panel, row, y)


def run(stem, jobs, fitted, refs, order, serve=commit, diagnose=confirm):
    actions = {}
    receipts = []
    for panel in PANELS:
        view, raw = inputs(panel)
        actions[panel], rows = serve(panel, view, raw, fitted, jobs)
        receipts.extend(rows)
        print(panel, len(rows), "purchase commitments", flush=True)
        del view, raw
    write(stem + "_actions", receipts)
    evidence = Articles()
    areas, prices = [], []
    marks = {q["panel"]: q for q in records("beacon_receipts")}
    for panel in PANELS:
        view, raw = inputs(panel)
        d = read(panel, "marks", marks[panel])
        ledger = build(view.y, raw, d["scores"], d["source"], d["article"])
        for k, (bits, bill) in actions[panel].items():
            evidence.add(panel, k, ledger, bits, bill)
        for notes, grid in diagnose(panel, view, raw, ledger, fitted, jobs, actions[panel]):
            areas.append(notes)
            prices.extend(grid)
        del view, raw, ledger
        print(panel, len(actions[panel]), "graded", flush=True)
    require(verify_prices(areas, prices) > 0, "Missing curve")
    write(stem + "_area", areas)
    dest = RESULTS / (stem + "_prices.csv.gz")
    with gzip.GzipFile(filename=str(dest), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=prices[0])
        writer.writeheader()
        writer.writerows(prices)
    print("published", evidence.publish(stem, refs, order), "article checks")
    return public(stem, jobs, refs, order)


def main():
    check_seals(
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-TEST",
        "FUSION-TEST",
        "FUSION-TEST-CODE",
        "CHIME-TEST",
        "CHIME-TEST-CODE",
        "LANTERN-TEST",
        "SNELL-PLAN",
        "SNELL-CORE-CODE",
        "SNELL-FIT-CODE",
        "SNELL-FIT",
        "SNELL-SELECT-CODE",
        "SNELL-SELECT",
        "SNELL-TEST-CODE",
    )
    jobs = rules()
    run("snell", jobs, models(), REFERENCES, queue(jobs))


if __name__ == "__main__":
    main()

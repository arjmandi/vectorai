"""Replay all policy choices and accuracy comparisons from numerical receipts."""

import csv
import gzip
import json
import sys

from src.data import RESULTS
from src.glimpse_policy import Panel, analyze
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glimpse_score import SELECT, menu
from .reader_replay import compare, records


def historical(split, rows):
    for cap, suffix in ((0, ""), (24, "_short")):
        if split == "val" and cap == 24:
            continue
        row = next(x for x in rows if x["method"] == "history" and x["cap"] == cap)
        data = records("recognition_" + split + suffix)
        oracle = next(x for x in data if x["method"] == "all" and x["cap"] == "0")
        print("previous", cap, row["top"], oracle["top"], row["rr"], oracle["rr"], flush=True)
        ensure(
            abs(row["top"] - float(oracle["top"])) < 1e-10
            and abs(row["rr"] - float(oracle["rr"])) < 1e-10
        )


def run(split, export):
    ensure(split in ("val", "test"))
    check_seals(
        "GLIMPSE-PLAN",
        "GLIMPSE-SCORES",
        "GLIMPSE-ANALYSIS",
        "GLIMPSE-FIT-PLAN",
        "GLIMPSE-" + split.upper() + "-SCORES",
    )
    desired = None
    if split == "test":
        check_seals("GLIMPSE-CHOICE", "GLIMPSE-VAL-REPORT")
        desired = json.loads(SELECT.read_bytes())
    prefix = f"glimpse_{split}_"
    with gzip.open(RESULTS / (prefix + "scores.csv.gz"), "rt") as f:
        p = Panel.load(csv.DictReader(f))
    ensure(set(p.by) == set(menu(desired["models"] if desired else None)))
    ensure((p.books, p.q) == ((19, 1312) if split == "val" else (15, 949)))
    choices, tables = analyze(p, split, desired)
    historical(split, tables["fixed"])
    if split == "val" and export:
        ensure(not SELECT.exists())
        SELECT.write_text(json.dumps(choices, indent=2) + "\n")
    ensure(choices == json.loads(SELECT.read_bytes()))
    print("choice", choices, flush=True)
    for k, data in tables.items():
        key = prefix + k
        if export:
            write(key, data)
        print(key, compare(records(key), data), flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "export"))
    run(sys.argv[1], len(sys.argv) == 3)

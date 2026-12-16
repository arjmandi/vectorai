"""Verify every saved receipt and then open outcome records. Publish aggregate sufficient statistics."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest, read
from src.data import CACHE, OUT
from src.velocity_store import check_seals
from src.verdict_bounds import SETS, proof, validate
from src.verdict_grade import Answers
from src.verdict_policy import COLLECTIONS, ORDER, PANELS
from src.verdict_stats import overview, parity, report

from .common import write
from .observation_log import archive
from .reader_replay import compare, load, records
from .verdict_service import capture, restore

CERTIFICATE = OUT / "verdict-fixed.json"


def labels(panel, y, raw):
    if panel in ORIGINAL:
        marks = next(v for v in records("beacon_receipts") if v["panel"] == panel)
        d = read(panel, "marks", marks)
        return Answers.make(y, raw, d["scores"], d["source"], d["article"])
    ref = next(v for v in records("crossing_audit") if v["panel"] == panel)
    path = CACHE / "checks" / f"{panel}-target.npz"
    require(ref["target_sha"] == digest(path), "Changed transfer grades")
    with np.load(path, allow_pickle=False) as t:
        return Answers.make(
            y, raw, t["grade"][:, :, [0, 4], 1].astype(float), t["source"], t["cluster"]
        )


def previous():
    return records("fusion_summary") + records("crossing_summary")


def replay():
    a = load("verdict")
    results = validate(json.loads(CERTIFICATE.read_text()), a)
    summary = list(overview(a, records("verdict_actions"), records("verdict_counts")))
    parity(summary, previous())
    results.update(summary=summary, **report(a))
    n = sum(compare(records("verdict_" + k), values) for k, values in results.items())
    print(n, "public rows verified")


def acquisitions(logs):
    meta = records("verdict_service")
    require(
        tuple(v["panel"] for v in meta) == tuple(PANELS) and len(logs) == len(meta) * len(ORDER),
        "Wrong panel list",
    )
    result = {}
    for row in meta:
        panel = row["panel"]
        y, raw, ids = capture(panel)
        acts = restore(row, logs, y, ids)
        result[panel] = y, raw, acts
    return result


def main():
    check_seals(
        "VERDICT-PLAN",
        "VERDICT-SERVICE-CODE",
        "VERDICT-SERVICE",
        "VERDICT-GRADE-CODE",
        "CROSSING-GRADE",
        "FUSION-TEST",
        "BEACON-GRADE",
    )
    logs = records("verdict_actions")
    planned = acquisitions(logs)
    print("verified all acquisitions", flush=True)
    entries = defaultdict(list)
    counts = []
    columns = {}
    denom = {}
    for panel, (y, raw, acts) in planned.items():
        book = labels(panel, y, raw)
        columns[panel] = {}
        denom[panel] = book.flags.sum(0).tolist()
        for key, answer in acts.items():
            row = book.score(answer.act.mask, answer.code)
            require(np.array_equal(row["tokens"], answer.act.billed), "Mismatched bill")
            entries[key].extend(dict(panel=panel, method=key, **t) for t in book.by_article(row))
            levels = np.bincount(SIZE[answer.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(levels)})
            )
            if key in SETS["adaptive_count"]:
                columns[panel][key] = book.columns(row)
        print(panel, denom[panel], len(acts), flush=True)
    data = archive("verdict", entries)
    rows = list(overview(data, logs, counts))
    parity(rows, previous())
    write("verdict_counts", counts)
    write("verdict_summary", rows)
    all_proofs = [proof(panel, tag, denom, columns) for panel in COLLECTIONS for tag in SETS]
    CERTIFICATE.write_text(json.dumps(all_proofs, indent=2, sort_keys=True) + "\n")
    for key, items in validate(json.loads(CERTIFICATE.read_text()), data).items():
        write("verdict_" + key, items)
    print("verified 18 exact lower bounds", flush=True)
    for k, values in report(data).items():
        write("verdict_" + k, values)
        print(k, len(values), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "verify":
        replay()
    else:
        main()

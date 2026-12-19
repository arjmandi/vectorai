"""Audit only the schema checks used by the official grading code."""

import sys
from collections import Counter

from src.twowiki import content_id, rows

from .common import write
from .two_titles import december


def valid(row):
    triples = row["evidences"]
    ids = row["evidences_id"]
    return not ids or (
        len(ids) == len(triples) and all(t[1] == u[1] for t, u in zip(triples, ids, strict=True))
    )


def eligible_ids(row, use):
    """Keep every example. Ignore only the inconsistent training ID list."""
    if not valid(row):
        if use == "dev":
            raise ValueError("Unexpected change to the evaluation roster")
        return {**row, "evidences_id": []}
    return row


def audit(release, use):
    partitions = {}
    it = {"apr": rows, "dec": december}[release]
    for row in it(use):
        if use == "train":
            h = int(content_id(row["question"]), 16) % 100
            part = "probe" if h < 5 else "control" if h < 10 else "stack" if h < 27 else "fit"
        else:
            part = use
        n = partitions.setdefault(
            part, Counter(entries=0, ids=0, length=0, order=0, repeated=0, conflict=0)
        )
        n["entries"] += 1
        ids = row["evidences_id"]
        if not ids:
            continue
        n["ids"] += 1
        gold = row["evidences"]
        if len(ids) != len(gold):
            n["length"] += 1
        elif not valid(row):
            a = [r[1] for r in ids]
            b = [r[1] for r in gold]
            n["order"] += 1
            n["repeated"] += int(len(set(a)) != len(a))
            n["conflict"] += int(sorted(a) != sorted(b))
    result = [dict(edition=release, split=k, **v) for k, v in sorted(partitions.items())]
    print(result, flush=True)
    write(f"fact_{release}_{use}_schema", result)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        audit(*job.split("_"))

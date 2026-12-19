"""Grade fixed responses and audit the new table after capture. No policy fitting here."""

import argparse
import csv

import numpy as np

from src.beacon import (
    COST,
    Outcomes,
    coordinate_table,
    input_audit,
    observation,
    outcomes,
    require,
    validate_paid,
)
from src.beacon_record import ALL, PANELS, digest, old_coordinates, oldpath, record
from src.beacon_record import read as restore
from src.channel import NAMES
from src.data import RESULTS, squad
from src.velocity_store import check_seals

from .common import score, write
from .recovery_panels import read, workload


def single(panel):
    require(panel in ALL, "Bad capture key")
    with (RESULTS / ("beacon_" + panel + ".csv")).open() as f:
        (row,) = list(csv.DictReader(f))
    require(
        row["panel"] == panel and digest(oldpath(panel)) == row["archive_sha"],
        "Mismatched paired table",
    )
    return row


def observed(panel, row):
    return observation(restore(panel, "open", row))


def predictions(panel, row, visible):
    archive = restore(panel, "full", row)
    require(set(archive) == {"raw"}, "Unknown observation")
    return validate_paid(visible, archive["raw"])


def original(panel, computed):
    with np.load(oldpath(panel), allow_pickle=False) as data:
        rows = [data[name] for name in NAMES]
    return Outcomes(
        np.column_stack([r[:, 5] for r in rows]),
        np.column_stack([r[:, 6] for r in rows]),
        computed.late,
        computed.hard,
        computed.article,
    ).validate()


def grades(y, raw, pages, addresses, refs):
    require(len(addresses) == len(raw) == len(refs), "Grade count")
    result = np.empty((*addresses.shape, 2), dtype=float)
    for i, j in np.ndindex(addresses.shape):
        page = pages[int(addresses[i, j])]
        for slot, (a, b) in enumerate(((y["starts"][i, j], y["ends"][i, j]), raw[i, j, :2])):
            lo, hi = int(a), int(b)
            require(
                0 <= lo < hi <= len(page) and page[lo:hi].strip() == page[lo:hi],
                "Invalid coordinates",
            )
            result[i, j, slot] = score(page[lo:hi], refs[i])[1]
    return result


def compare(panel, job, data):
    row = single(panel)
    y = observed(panel, row)
    raw = predictions(panel, row, y)
    index = restore(panel, "index", row)
    keys = index["requests"]
    ids = index["ids"]
    require(np.array_equal(keys, workload(data)[: len(keys)]), "Wrong queue")
    props, positions = old_coordinates(panel, keys)
    checks = input_audit(y, ids, raw, props, positions)
    for name, value in checks.items():
        require(value == int(row[name]), "Wrong replay discrepancy")
    require(
        all(checks[t] == 0 for t in ("addresses", "priority", "changed_0", "changed_8")),
        "Different candidate sets, first or final answers",
    )
    scores = grades(y, raw, data.docs, ids, [data.refs[k] for k in keys])
    source = ids == data.labels[keys, None]
    article = data.cluster[keys]
    current = outcomes(y, raw, scores, source, article)
    baseline = original(panel, current)
    coordinates = coordinate_table(y, raw)
    same = np.all(positions == coordinates, axis=2)
    require(
        np.array_equal(baseline.f1[same], current.f1[same])
        and np.array_equal(baseline.source[same], current.source[same]),
        "Grade disagreement",
    )
    with np.load(oldpath(panel), allow_pickle=False) as archive:
        for name in NAMES:
            t = archive[name]
            for i, k in enumerate(keys):
                doc, a, b = map(int, t[i, 1:4])
                require(
                    (doc == data.labels[k]) == t[i, 6]
                    and score(data.docs[doc][a:b], data.refs[k]) == (t[i, 4], t[i, 5]),
                    "Archival grade mismatch",
                )
    stats = []
    for j, cost in enumerate(COST):
        diff = current.f1[:, j] - baseline.f1[:, j]
        delta = current.source[:, j].astype(float) - baseline.source[:, j]
        stats.append(
            dict(
                panel=panel,
                reads=cost,
                n=len(ids),
                same=int(same[:, j].sum()),
                f1_replay=current.f1[:, j].mean(),
                f1_live=baseline.f1[:, j].mean(),
                source_replay=current.source[:, j].mean(),
                source_live=baseline.source[:, j].mean(),
                better=int((diff > 0).sum()),
                worse=int((diff < 0).sum()),
                found=int((delta > 0).sum()),
                lost=int((delta < 0).sum()),
                late=int(current.late.sum()),
                hard=int(current.hard.sum()),
            )
        )
    receipt = dict(
        panel=panel,
        n=len(ids),
        audited=5 * len(ids),
        pairs=ids.size,
        grades=scores.size,
        **record(panel, "marks", dict(scores=scores, source=source, article=article)),
    )
    print(job, panel, receipt["n"], receipt["grades"], [int(z["same"]) for z in stats], flush=True)
    return stats, receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("pilot", "grade"))
    job = parser.parse_args().job
    check_seals("BEACON-PLAN", "BEACON-CAPTURE-CODE", "BEACON-GRADE-CODE", "BEACON-PILOT")
    using = [("pilot", squad("check"))]
    if job == "grade":
        check_seals("BEACON-PANEL")
        using = list(read())
    results = [compare(k, job, p) for k, p in using]
    prefix = "beacon_" if job == "grade" else "beacon_pilot_"
    if job == "grade":
        require(tuple(row["panel"] for _, row in results) == PANELS, "Missing grade files")
        masks = [sum(int(x[0][name]) for x, _ in results) for name in ("n", "late", "hard")]
        require(masks == [30000, 1244, 480], "Mismatch in protected groups")
    write(prefix + "grades", [v for w, _ in results for v in w])
    write(prefix + "receipts", [v for _, v in results])


if __name__ == "__main__":
    main()

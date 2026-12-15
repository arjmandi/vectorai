"""Use the published alignment only after every rank list and record has been bound."""

from collections import defaultdict

import numpy as np

from src.data import RESULTS, ROOT
from src.edge_data import digest
from src.shelves_grade import SEEDS, TASK, paired, report

from .bearings_grade import FIELDS, quality
from .common import write
from .hop_eval import Evidence
from .shelves_plan import FOLDER, TITLES, read_csv, selection
from .shelves_run import inspect
from .volume_data import full, gold

DIRECT = ("trained", "bm", "dense", "late", "mixed")


def verify():
    filename = ROOT / "SHELVES-READY.sha256"
    files = {
        f"results/shelves_{k}.csv"
        for k in ("records", "source", "write", "times", "checks", "ranks")
    }
    for row in filename.read_text().splitlines():
        h, name = row.split("  ", 1)
        if name not in files or digest(ROOT / name) != h:
            raise ValueError("Check prior freeze")
        files.remove(name)
    if files:
        raise ValueError("Missing summary table")
    _, specs = selection()
    checks = read_csv("ranks")
    if tuple(int(x["book"]) for x in checks) != TITLES:
        raise ValueError("Incomplete panel")
    for row, b in zip(checks, TITLES, strict=True):
        report_data = inspect(b, specs[b])[-1]
        if any(str(report_data[k]) != v for k, v in row.items()):
            raise ValueError("Unexpected change to a rank list")


def measures(label, decisions, guidance):
    direct = label in DIRECT
    ids = decisions[label]
    quality_scores = quality(guidance, ids)
    a = np.sort(decisions["reference"][:, :8], axis=1)
    b = np.sort(ids[:, :8], axis=1)
    overlap = (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)
    if direct:
        detail = np.full((len(ids), 9), np.nan)
        detail[:, 2] = overlap
        detail[:, 5] = overlap == 1
    else:
        detail = decisions["metric_" + label]
        np.testing.assert_array_equal(detail[:, 2], overlap)
    return np.column_stack((detail, quality_scores))


def main():
    if FIELDS != TASK:
        raise ArithmeticError("Changed evidence metrics")
    verify()
    group = defaultdict(list)
    parts = []
    expected = None
    for b in TITLES:
        meta = Evidence(full(b), gold(b))
        parts.append((np.full(meta.n, b), meta.hops, meta.strict, meta.aligned))
        with np.load(FOLDER / f"orders-{b}.npz", allow_pickle=False) as data:
            readers = sorted(k for k in data.files if not k.startswith("metric_"))
            if len(readers) != 18 or (expected is not None and readers != expected):
                raise ValueError("Missing comparison")
            expected = readers
            for name in readers:
                group[name].append(measures(name, data, meta))
    scores = {k: np.concatenate(v) for k, v in group.items()}
    books, hops, strict, aligned = [np.concatenate(x) for x in zip(*parts, strict=True)]
    if (len(books), int(strict.sum()), int(aligned.sum())) != (1547, 1469, 1513):
        raise ValueError("Different query availability")
    sizes = [len(x[0]) for x in parts]
    rows = report(scores, books, hops, strict, aligned)
    intervals = [row for mode in SEEDS for row in paired(scores, sizes, mode)]
    np.savez_compressed(
        RESULTS / "shelves_panels.npz",
        books=books,
        hops=hops,
        strict=strict,
        aligned=aligned,
        **scores,
    )
    write("shelves_scores", rows)
    write("shelves_pairs", intervals)
    for r in intervals:
        print(
            r["unit"],
            r["control"],
            r["metric"],
            *(round(float(r[k]), 5) for k in ("estimate", "lower", "upper")),
            flush=True,
        )
    print("done", len(rows), len(intervals), flush=True)


if __name__ == "__main__":
    main()

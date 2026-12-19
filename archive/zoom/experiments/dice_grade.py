"""Score immutable quotations. Replay from anonymous public article totals."""

import csv
import gzip
import io
import sys

import numpy as np

from src.beacon import locate, profile, require, strength
from src.beacon_panel import development
from src.data import CACHE, RESULTS, squad
from src.dice_grade import POLICIES, analyze, record
from src.halo import TIMES
from src.velocity_store import check_seals

from .common import score, write
from .dice_trial import file
from .nearby_data import BANK, file_digest
from .reader_replay import records

ARCHIVE = RESULTS / "dice_articles.csv.gz"


def grade():
    case = squad("check")
    y, paid, grades, source, article = development("check")
    with np.load(CACHE / "checks" / "check-input.npz") as f:
        ids, rows = f["ids"], f["rows"]
    with np.load(BANK / "check_doc.npz") as f:
        ptr, slots = f["ptr"], f["slots"]
    i, j = np.arange(len(ids)), locate(y)
    doc = ids[i, j]
    lengths = np.diff(ptr)[doc]
    flags = np.column_stack((np.ones((len(i), 2), bool), *profile(y, source)))
    require(
        np.array_equal(article, case.cluster[rows])
        and np.array_equal(doc == case.labels[rows], source[i, j]),
        "Different answers",
    )
    ref = grades[i, strength(y, paid).argmax(1), 1]
    data = []
    previous = None
    cache = {}

    def one(index, a, b):
        key = (int(index), int(a), int(b))
        if key not in cache:
            passage = case.docs[doc[index]]
            base = ptr[doc[index]]
            left, right = slots[base + a, 0], slots[base + b - 1, 1]
            text = passage[left:right]
            require(
                len(text) == right - left and text.strip() == text and text,
                "Not a source quotation",
            )
            cache[key] = float(np.float32(score(text, case.refs[rows[index]])[1]))
        return cache[key]

    timing = records("dice_time")
    for t, d in zip(TIMES, records("dice_trial"), strict=True):
        require(
            float(d["strength"]) == t and file_digest(file(t)) == d["sha"],
            "Unsealed interval choice",
        )
        with np.load(file(t)) as f:
            act = {k: f[k] for k in f}
        require(np.array_equal(act["pointer"], y["head"][i, j, :2]), "New original answer")
        require(previous is None or np.array_equal(previous, act["cuts"]), "Changed opening gate")
        previous = act["cuts"]
        table = {}
        for k in POLICIES:
            a = act[k]
            require(
                a.shape == (len(i), 2)
                and (a[:, 0] >= 0).all()
                and (a[:, 0] < a[:, 1]).all()
                and (a[:, 1] <= lengths).all()
                and (a[:, 1] - a[:, 0] <= 30).all(),
                "Not a legal interval",
            )
            if k not in ("pointer", "exact"):
                flag = act["cert_" + k]
                same = (a == act["exact"]).all(1)
                row = next(z for z in timing if float(z["strength"]) == t and z["policy"] == k)
                require(
                    len(flag) == len(i)
                    and np.isin(flag, [0, 1]).all()
                    and same.sum() == int(row["correct"])
                    and flag.sum() == int(row["certified"])
                    and not ((flag == 1) & ~same).any(),
                    "Changed certificate",
                )
            table[k] = np.fromiter(
                (one(r, u, v) for r, (u, v) in enumerate(a)), float, count=len(a)
            )
        require(np.array_equal(table["pointer"], grades[i, j, 0]), "Different word metric")
        data.extend(record(t, act, table, ref, article, flags))
    with gzip.GzipFile(str(ARCHIVE), "wb", mtime=0) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    print("verified source extractions", len(cache), flush=True)


def main():
    check_seals(
        "DICE-PLAN",
        "DICE-NUMERIC",
        "DICE-TRIAL-CODE",
        "DICE-TRIAL",
        "DICE-GRADE-CODE",
        "HALO-GRADE",
        "HALO-ERROR",
    )
    export = sys.argv[1:] == ["export"]
    require(export or len(sys.argv) == 1, "Omit arguments or use export")
    if export:
        grade()
    with gzip.open(ARCHIVE, "rt", newline="") as f:
        data = list(csv.DictReader(f))
    out = analyze(data)
    old = {int(z["pct"]): z for z in records("halo_errors") if z["view"] == "times"}
    for row in out[0]:
        require(
            abs((row["original"] - row["reader"]) - float(old[row["pct"]]["first"])) < 1e-12,
            "Old cuts changed",
        )
    for name, rows in zip(("dice_quality", "dice_changes"), out, strict=True):
        if export:
            write(name, rows)
        for actual, claimed in zip(records(name), rows, strict=True):
            require(
                set(actual) == set(claimed)
                and all(
                    actual[k] == v
                    if isinstance(v, str)
                    else abs(float(actual[k]) - float(v)) < 1e-11
                    for k, v in claimed.items()
                ),
                "Result changed",
            )
    print("verified", len(data), "article sums", *(len(rows) for rows in out))


if __name__ == "__main__":
    main()

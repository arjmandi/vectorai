"""Group the two editions of the same work in the service clock."""

import csv
from collections import defaultdict

from src.data import RESULTS
from src.stream_grade import compare


def panel(rows, unit):
    pooled = defaultdict(lambda: {"seconds": 0.0, "search": 0.0})
    for r in rows:
        book = r["book"]
        if book == "all":
            continue
        b = int(book)
        if b == 37 and unit == "omit":
            continue
        j = 35 if b == 37 and unit == "work" else b
        k = (j, r["input"], r["method"])
        for field in ("seconds", "search"):
            pooled[k][field] += float(r[field])
    x = [dict(book=j, input=a, method=b, **z) for (j, a, b), z in pooled.items()]
    books = sorted({key[0] for key in pooled})
    if len(books) != (16 if unit == "edition" else 15) or len(x) != 7 * len(books):
        raise ValueError("Missing or repeated arm")
    return [dict(unit=unit, **row) for row in compare(x, books)]


def main():
    with (RESULTS / "stream_long_totals.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = [x for unit in ("edition", "work", "omit") for x in panel(rows, unit)]
    with (RESULTS / "stream_long_pairs.csv").open(newline="") as f:
        for x, y in zip(out[:8], csv.DictReader(f), strict=True):
            for key, v in y.items():
                if isinstance(x[key], str):
                    if v != x[key]:
                        raise ValueError("Wrong arm")
                elif abs(float(v) - x[key]) > 1e-10:
                    raise ValueError("Changed original ratio")
    with (RESULTS / "stream_long_sensitivity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()

"""Fit and independently round-trip the dictionary before new validation scores."""

import csv
import time

import numpy as np

from src.edge_data import digest
from src.vertex_atlas import BANK, DIRECTIONS, Atlas, fit
from src.vertex_data import RESULTS, titles


def main():
    rows = []

    def log(b, n, tokens, types, records, seconds):
        rows.append(dict(book=b, n=n, tokens=tokens, types=types, records=records, seconds=seconds))
        print(b, n, types, records, round(seconds, 2), flush=True)

    t = time.perf_counter()
    a, q, counts = fit(titles("train"), log)
    BANK.write_bytes(a.export())
    np.save(DIRECTIONS, q, allow_pickle=False)
    verified = Atlas.read(BANK.read_bytes())
    if verified.key != a.key or not np.array_equal(np.load(DIRECTIONS), q):
        raise ValueError("Dictionary changed on disk")
    elapsed = time.perf_counter() - t
    record = dict(
        books=len(rows),
        n=len(q),
        tokens=int(counts.sum()),
        types=int((counts > 0).sum()),
        records=sum(r["records"] for r in rows),
        size=BANK.stat().st_size,
        expanded=sum(x.nbytes for x in vars(verified).values()),
        sha256=digest(BANK),
        directions=digest(DIRECTIONS),
        seconds=elapsed,
    )
    for name, data in (("atlas", [record]), ("atlas_sources", rows)):
        with (RESULTS / f"vertices_{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    print(record, flush=True)


if __name__ == "__main__":
    main()

"""Build the training-only second dictionary and fingerprint the assignment tree."""

import time

from src.edge_data import digest
from src.vertex_centroids import BOOK, COARSE, FINE, PROBES, TRAIN_ROWS, train
from src.vertex_data import titles

from .common import write


def main():
    start = time.perf_counter()

    def log(*parts):
        print(*parts, round(time.perf_counter() - start, 2), flush=True)

    t = titles("train")
    bank = train(t, log=log)
    BOOK.write_bytes(bank.export())
    elapsed = time.perf_counter() - start
    record = dict(
        books=len(t),
        rows=len(t) * TRAIN_ROWS,
        coarse=COARSE,
        leaves=COARSE * FINE,
        probes=PROBES,
        bytes=BOOK.stat().st_size,
        seconds=elapsed,
        sha256=digest(BOOK),
    )
    write("vertices_centroids", [record])
    print(record, flush=True)


if __name__ == "__main__":
    main()

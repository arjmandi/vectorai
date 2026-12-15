"""Seal the common static tables before fitting or testing a neural replacement."""

import time

import numpy as np

from src.edge_data import digest
from src.twins_means import TABLES, build
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write


def main():
    for k in (
        "TWINS",
        "TWINS-TEACHER",
        "TWINS-BANK",
        "TWINS-MEANS",
        "VERTICES-TRAIN_DOCS",
        "VERTICES-TRAIN_ASK",
        "VERTICES-TRAIN_CODES",
    ):
        verify(k + ".sha256")
    start = time.perf_counter()
    q, d = build(titles("train"))
    np.savez(TABLES, queries=q.value(), passages=d.value())
    row = dict(
        books=16,
        types_question=np.count_nonzero(q.weight),
        types_passage=np.count_nonzero(d.weight),
        size=TABLES.stat().st_size,
        seconds=time.perf_counter() - start,
        sha256=digest(TABLES),
    )
    write("twins_tables", [row])
    print(row)


if __name__ == "__main__":
    main()

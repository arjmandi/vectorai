"""Collect an additional channel emitted by the same model for rare duration questions."""

import sys
from time import perf_counter

import numpy as np

from src.fact_codec import RELATIONS
from src.fact_index import Archive, Slice
from src.fact_time import DATES, duration
from src.two_scoring import surface

from .common import write
from .fact_data import WORK
from .fact_encode import predictor
from .fact_roster import add, checked


def file(name, writer=""):
    return WORK / ("lifetime-" + name + ("-" + writer + ".npy" if writer else ".npz"))


def prepare(name):
    start = perf_counter()
    pending = {}
    n = 0
    for q, _key, f, choices in checked(name):
        if not duration(f):
            continue
        n += 1
        table = surface(q)
        for t in {v for selected in choices.values() for v in selected}:
            for role in DATES:
                add(pending, t, table[t], role)
    rows = ((h, *pending[h]) for h in sorted(pending))
    counts = dict(name=name, n=n, sources=len(pending), channels=2 * len(pending))
    if n:
        archive = Archive.from_sources(rows)
        if set(archive.roles) != set(map(RELATIONS.index, DATES)):
            raise ValueError("Check date channels")
        archive.store(file(name))
        counts.update(tokens=len(archive.data.ids), bytes=file(name).stat().st_size)
    counts["seconds"] = perf_counter() - start
    print(counts, flush=True)
    write(f"fact_{name}_ages", [counts])


def retrieve(name, writer):
    return Slice(Archive.open(file(name)), np.load(file(name, writer), mmap_mode="r"))


def compute(writer, names):
    fn = predictor(writer, 2)
    for name in names:
        if not file(name).is_file():
            raise ValueError("Missing time sources")
        src = Archive.open(file(name))
        batch = Slice.write(src, fn)
        np.save(file(name, writer), batch.scores)
        print(writer, name, len(src.names), file(name, writer).stat().st_size, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        for task in sys.argv[2:]:
            prepare(task)
    else:
        compute(sys.argv[1], sys.argv[2:])

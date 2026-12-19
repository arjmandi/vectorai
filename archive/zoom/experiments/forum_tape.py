"""Create the review tape on the complete corpus, independent of all query purchases."""

import sys
from time import perf_counter as clock

import numpy as np

from src.review_tokens import Tape

from .common import write
from .forum_cases import reviews
from .forum_index import ORDER, load, path
from .race_data import encode, tokenizer


def file(name, view):
    return path(name, view, "tape")


def prepare(b, view):
    name = b.task
    dest = file(name, view)
    texts = getattr(b, view)
    start = clock()
    t = tokenizer()
    opened = clock()
    Tape.write(t, texts, dest)
    built = clock()
    loaded = Tape.open(dest)
    ready = clock()
    with np.load(path(name, "full")) as f:
        ids = f["static"][:, :32]
    with np.load(reviews(name, "full", view)) as f:
        np.testing.assert_array_equal(ids, f["ids"])
        fees = f["lengths"]
    queries = loaded.ask(t, b.questions, ids)
    np.testing.assert_array_equal(queries.prices, fees)
    sample = np.random.default_rng(116).choice(ids.size, 192, replace=False)
    grid = tuple(zip(*np.unravel_index(sample, ids.shape), strict=True))
    cases = [(b.questions[i], texts[ids[i, j]]) for i, j in grid]
    baseline = encode(tokenizer(), cases)
    for (i, j), seq in zip(grid, baseline, strict=True):
        np.testing.assert_array_equal(queries.row(i, j), seq)
    return dict(
        name=name,
        view=view,
        documents=len(texts),
        items=ids.size,
        queries=len(ids),
        checks=len(grid),
        tokens=len(loaded.ids),
        bytes=dest.stat().st_size,
        init_s=opened - start,
        write_s=built - opened,
        open_s=ready - built,
    )


def run(phase):
    if phase not in ("pilot", "test"):
        raise ValueError(phase)
    records = []
    for name in ORDER[:1] if phase == "pilot" else ORDER:
        b = load(name)
        for view in ("title", "full"):
            x = prepare(b, view)
            print(name, view, x["documents"], x["bytes"], round(x["write_s"], 3), flush=True)
            records.append(x)
            write("forum_tape_" + phase, records)


if __name__ == "__main__":
    run(sys.argv[1])

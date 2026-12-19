"""Write the term responses book by book without reading question text for estimation."""

import sys
import time

import numpy as np

from src.data import CACHE, OUT
from src.library_search import MiniBook
from src.source_terms import dictionary, learn, length, packed

from .common import write
from .library_fit import path
from .volume_data import titles

HOME = CACHE / "lexicon"
SAVE = OUT / "lexicon"
POINTS = (1, 8, 32)
SOURCES = ("bge", "sse")


def file(j, key, step):
    return HOME / f"book-{j}-{key}-{step}.npy"


def compile_book(j, key, b, x):
    d = b.bank[key]
    base = np.linalg.norm(d - d.mean(0))
    total = 0.0
    started = time.perf_counter()
    for r in learn(x, d, 1.0, POINTS):
        now = time.perf_counter()
        total += now - started
        target = file(j, key, r.step)
        values = packed(r.h)
        packed_end = time.perf_counter()
        np.save(target, values)
        end = time.perf_counter()
        bound = length(r.h - values)
        q = length(r.h)
        yield dict(
            book=j,
            model=key,
            step=r.step,
            n=x.shape[0],
            vocab=x.shape[1],
            nnz=x.nnz,
            d=d.shape[1],
            solve=total,
            packing=packed_end - now,
            writing=end - packed_end,
            bytes=target.stat().st_size,
            target=base,
            objective=r.objective,
            residual=r.residual,
            bound=r.error_bound,
            weights=q,
            rounding=bound,
            relative=bound / q,
        )
        started = time.perf_counter()


def run(part):
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    rows = []
    for j in titles(part):
        b = MiniBook.load(path(j), "dense")
        start = time.perf_counter()
        x = dictionary(b.saved["tfidf"])
        cost = time.perf_counter() - start
        for key in SOURCES:
            records = list(compile_book(j, key, b, x))
            rows.extend([dict(**r, incidence=cost) for r in records])
            print(
                j,
                key,
                x.shape[1],
                round(records[-1]["solve"], 3),
                round(records[-1]["residual"], 5),
                flush=True,
            )
    write(f"lexicon_bank_{part}", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("train", "val", "test")
        run(job)

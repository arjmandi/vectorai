"""Compile the two extra document signals separately, with actual byte charges."""

import sys
from time import perf_counter as clock

from scipy import sparse

from src.coincident_text import Words, expanded, read_sparse
from src.data import CACHE, OUT
from src.library_search import MiniBook

from .common import write
from .dictionary_parity import load
from .library_fit import path
from .volume_data import full, titles

HOME = CACHE / "coincidence"
SAVE = OUT / "coincidence"


def file(j, name):
    return HOME / f"{j}-{name}.npz"


def build(part):
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    s = clock()
    model = load("shimmer")
    loadcost = clock() - s
    log = []
    for j in titles(part):
        b = MiniBook.load(path(j), "terms")
        x = full(j)["docs"]
        t0 = clock()
        u = Words.compile(b, x)
        t1 = clock()
        u.save(file(j, "word"))
        t2 = clock()
        v = Words.load(file(j, "word"))
        t3 = clock()
        assert (v.idx == u.idx).all() and (u.weights == v.weights).all()
        t4 = clock()
        h = expanded(model, x)
        t5 = clock()
        sparse.save_npz(file(j, "semantic"), h, compressed=False)
        t6 = clock()
        r = read_sparse(file(j, "semantic"))
        t7 = clock()
        assert (h != r).nnz == 0
        row = dict(
            book=j,
            n=len(x),
            length=len(v.idx),
            terms=len(v.weights),
            sparse=h.nnz,
            weights=loadcost,
            words=t1 - t0,
            save_words=t2 - t1,
            read_words=t3 - t2,
            semantic=t5 - t4,
            save_semantic=t6 - t5,
            read_semantic=t7 - t6,
            word_bytes=file(j, "word").stat().st_size,
            semantic_bytes=file(j, "semantic").stat().st_size,
        )
        log.append(row)
        print(j, len(x), row["length"], row["sparse"], round(t7 - t0, 3), flush=True)
    write("coincidence_build_" + part, log)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("train", "val", "test")
        build(job)

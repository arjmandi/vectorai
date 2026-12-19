"""Assign an ordered bin to every magnitude from the fitting books alone."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.grove import CELLS, DIM
from src.guten import check
from src.velocity_store import check_seals
from src.willow import COUNT, METHODS, histogram, train

from .common import write
from .guten_data import catalog
from .reader_replay import records
from .veto_views import arrays, save
from .willow_capture import read

FILE = OUT / "willow-codebooks.npz"
KEYS = ("labels", "low", "bits", "means")


def inventory():
    rows = {r["book"]: r for r in records("willow_capture")}
    check(len(rows) == 100)
    return rows


def dictionaries(count):
    check(
        len(count) == 24
        and count.shape == (24, COUNT)
        and count.dtype == np.int64
        and count.min() >= 0
    )
    return {k: train(count.sum(0), k) for k in METHODS}


def restore():
    check_seals(
        "WILLOW-TEST-PLAN",
        "WILLOW-CORE",
        "WILLOW-FIT-CODE",
        "WILLOW-FIT",
        "WILLOW-CAPTURE",
        "WILLOW-CAPTURE-CODE",
        "GUTEN-DATA",
    )
    z = arrays(FILE)
    modes = z.pop("modes")
    books = z.pop("books")
    count = z.pop("counts")
    labels = catalog("train")
    check(tuple(modes) == METHODS and books.tolist() == [int(m["book"]) for m in labels])
    stats = inventory()
    for c, m, r in zip(count, labels, records("willow_histogram"), strict=True):
        t = stats[m["book"]]
        check(t["split"] == "train" and r["book"] == m["book"] and r["sha"] == t["sha"])
        check(c.sum() == int(t["regions"]) * CELLS * DIM == int(r["samples"]))
        check(int(r["observed"]) == np.count_nonzero(c))
    group = dictionaries(count)
    check(set(z) == set(KEYS))
    for k in KEYS:
        a = np.stack([getattr(v, k) for v in group.values()])
        # One-ULP differences in C library cube roots can change the
        # assignment only at a boundary. This is intentionally a strict check.
        check(z[k].dtype == a.dtype and np.array_equal(a, z[k]))
    for (key, v), r in zip(group.items(), records("willow_fit"), strict=True):
        check(r["mode"] == key and r["fixed"] == str(v.fixed) and int(r["bytes"]) == v.size)
        check(int(r["active"]) == len(np.unique(v.labels)) and int(r["max"]) == v.bits.max())
    return group


def run():
    check_seals(
        "WILLOW-TEST-PLAN",
        "WILLOW-CORE",
        "WILLOW-FIT-CODE",
        "WILLOW-CAPTURE",
        "WILLOW-CAPTURE-CODE",
        "GUTEN-DATA",
    )
    check(
        not FILE.exists()
        and all(not (RESULTS / (n + ".csv")).exists() for n in ("willow_histogram", "willow_fit"))
    )
    stats = inventory()
    counts = []
    items = []
    for m in catalog("train"):
        x, r = read(m, stats[m["book"]])
        t = clock()
        a = histogram(x)
        counts.append(a)
        items.append(
            dict(
                book=m["book"],
                samples=int(a.sum()),
                observed=int(np.count_nonzero(a)),
                sha=r["sha"],
                seconds=clock() - t,
            )
        )
    tally = np.stack(counts)
    tables = []
    results = []
    for k in METHODS:
        t = clock()
        code = train(tally.sum(0), k)
        elapsed = clock() - t
        tables.append(code)
        results.append(
            dict(
                mode=k,
                active=len(np.unique(code.labels)),
                fixed=code.fixed,
                max=int(code.bits.max()),
                bytes=code.size,
                encode=code.labels.nbytes,
                expanded=code.size + code.means.size * 6,
                seconds=elapsed,
            )
        )
    out = {k: np.stack([getattr(d, k) for d in tables]) for k in KEYS}
    out.update(
        counts=tally, modes=np.array(METHODS), books=np.array([int(r["book"]) for r in items], "i4")
    )
    save(False, FILE, out)
    write("willow_histogram", items)
    write("willow_fit", results)
    print("fit", int(tally.sum()), "entries", FILE.stat().st_size)


if __name__ == "__main__":
    check(sys.argv[1:] in (["fit"], ["verify"]))
    if sys.argv[1] == "fit":
        run()
    else:
        print("verified", list(restore()))

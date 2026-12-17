"""Coordinates that are available before any answer call. Do not copy scored responses."""

import sys

import numpy as np

from src.data import OUT
from src.guten import Shelf, check
from src.guten_clauses import Library
from src.velocity_store import check_seals

from .guten_data import catalog, inputs

FILE = OUT / "veto-support.npz"


def book_coordinates(shelf, left, right):
    geometry = Library.build(shelf)
    idx = shelf.left.searchsorted(left)
    check(np.array_equal(shelf.left[idx], left) and np.array_equal(shelf.right[idx], right))
    unique, where = np.unique(idx.ravel(), return_inverse=True)
    group, p, length = geometry.sample(unique)
    offsets = p - shelf.left[unique][group, None]
    check((np.abs(offsets) <= 512).all())
    return dict(
        extent=offsets.astype("<i2"),
        source=shelf.left[unique],
        count=length,
        ref=where.reshape(idx.shape),
    )


def extract():
    check_seals("VETO-PLAN", "VETO-INPUTS-CODE", "GUTEN-CERTIFICATES", "GUTEN-CLAUSES")
    with np.load(OUT / "guten-atoms.npz") as f:
        left = f["left"]
        right = left + f["width"]
    index = []
    coords = []
    pieces = []
    starts = []
    limits = []
    n0 = 0
    for m, lo, hi in zip(catalog("test"), left, right, strict=True):
        shelf = Shelf.build(inputs(m).chunks)
        v = book_coordinates(shelf, lo, hi)
        index.append(v["ref"] + n0)
        coords.append(v["extent"])
        pieces.append(v["count"])
        starts.append(v["source"])
        limits.append((int(m["book"]), shelf.n))
        n0 += len(v["source"])
    ptr = np.r_[0, np.cumsum(np.concatenate(pieces))]
    z = dict(
        books=np.asarray(limits, "<i4"),
        src=np.concatenate(starts).astype("<i4"),
        ref=np.asarray(index, "<i4"),
        ptr=ptr.astype("<i4"),
        ends=np.vstack(coords),
    )
    check(z["ref"].shape == left.shape and np.array_equal(z["src"][z["ref"]], left))
    check(ptr[-1] == len(z["ends"]) <= 2**31 - 1 and np.all(np.diff(ptr) > 0))
    return z


def main(export):
    v = extract()
    if export:
        with FILE.open("xb") as f:
            np.savez_compressed(f, **v)
    with np.load(FILE) as f:
        check(set(v) == set(f.files) and all(np.array_equal(a, f[k]) for k, a in v.items()))
    print(
        "books",
        len(v["books"]),
        "cores",
        len(v["src"]),
        "phrases",
        len(v["ends"]),
        "bytes",
        FILE.stat().st_size,
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "export")

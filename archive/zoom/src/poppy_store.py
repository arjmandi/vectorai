"""Numerical alternative graphs plus private feature matrices, without references."""

import csv
from dataclasses import dataclass

import numpy as np

from .guten import check
from .tulip import ROOT, digest
from .velocity_store import check_seals

HOME = ROOT / "tmp" / "poppy"
SPLITS = {"val": 16, "test": 60}
COUNT = 220
PER = 30


def read(key):
    with (ROOT / "results" / ("poppy_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def address(book, kind):
    return HOME / (str(book) + "-" + kind + ".npz")


def inventory(split):
    check_seals(
        "POPPY-" + split.upper() + "-FEATURES",
        "POPPY-STORE-CODE",
        "POPPY-FEATURE-CODE",
        "POPPY-FIELD-CODE",
        "POPPY-FIELD-PLAN",
        "POPPY-INPUT-CODE",
    )
    rows = read(split + "_features")
    check(len(rows) == len(set(t["book"] for t in rows)) == SPLITS[split])
    check(
        all(
            t["split"] == split and int(t["questions"]) == PER and int(t["policies"]) == COUNT
            for t in rows
        )
    )
    return rows


@dataclass(frozen=True)
class Layout:
    sizes: np.ndarray
    index: np.ndarray
    bits: np.ndarray

    @property
    def ptr(self):
        return np.r_[0, np.cumsum(self.sizes, dtype="i8")]

    @property
    def start(self):
        return self.ptr[:-1].reshape(-1, 3)

    @property
    def locations(self):
        return self.start[:, None, :] + self.index

    def links(self):
        n = 0
        for a, b, c in self.sizes.astype("i8"):
            i, j = n + a * b, n + (a + c) * b
            yield self.bits[n:i].reshape(a, b), self.bits[i:j].reshape(b, c)
            n = j
        check(n == len(self.bits))

    def verify(self):
        check(self.sizes.shape == (PER, 3) and np.all((self.sizes >= 1) & (self.sizes <= COUNT)))
        check(
            self.index.shape == (PER, COUNT, 3)
            and self.index.dtype.kind in "iu"
            and self.sizes.dtype.kind in "iu"
        )
        check((self.index >= 0).all() and (self.index < self.sizes[:, None, :]).all())
        check(self.bits.dtype.kind == "b" and self.bits.ndim == 1)
        check(np.array_equal(np.unique(self.locations), np.arange(self.ptr[-1])))
        for first, last in self.links():
            check(first.any() and last.any() and np.any(first.any(0) & last.any(1)))
        return self


def graph(r, values=True):
    f = address(r["book"], "features")
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        a = Layout(z["sizes"], z["index"], z["bits"]).verify()
        policies = z["policies"].tolist()
        fields = z["fields"].tolist()
        x = z["values"] if values else None
    check(
        len(policies) == len(set(policies)) == COUNT
        and len(fields) == len(set(fields)) == int(r["features"])
    )
    check(int(r["nodes"]) == a.ptr[-1])
    if values:
        check(
            x.shape == (a.ptr[-1], len(fields))
            and x.dtype == np.dtype("float32")
            and np.isfinite(x).all()
        )
    return a, tuple(policies), tuple(fields), x

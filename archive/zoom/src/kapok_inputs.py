"""Reproducible, unmarked blocks aligned to each pre-existing address digest."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .guten import check
from .kapok import SIZES, aligned
from .kapok_bank import HOME, chunks, stream
from .kapok_features import features
from .kapok_response import Response
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals


@dataclass
class Batch:
    names: tuple
    ptr: np.ndarray
    x: np.ndarray
    support: np.ndarray
    outer: np.ndarray

    @classmethod
    def make(cls, values):
        names, x, outer, support = zip(*values, strict=True)
        check(all(k == names[0] for k in names))
        ptr = np.cumsum([0, *map(len, x)], dtype="i")
        return cls(names[0], ptr, np.vstack(x), np.concatenate(support), np.vstack(outer))

    def validate(self):
        check(self.x.dtype == np.float32 and len(self.names) == len(set(self.names)))
        check(self.x.shape == (len(self.support), len(self.names)))
        check(self.outer.shape == (len(self.support), 2) and self.support.dtype == np.uint16)
        check(self.ptr[0] == 0 and self.ptr[-1] == len(self.x) and (np.diff(self.ptr) > 0).all())
        check((self.x[:, self.names.index("witnesses")] == np.bitwise_count(self.support)).all())
        check((self.x[:, self.names.index("closed")] == self.outer[:, 1] - self.outer[:, 0]).all())
        check(np.isfinite(self.x).all() and (self.outer[:, 1] > self.outer[:, 0]).all())
        return self

    def save_data(self):
        return {k: np.asarray(v) for k, v in vars(self).items()}

    def response(self):
        return Response(self.ptr, self.support, self.outer)

    def column(self, name):
        return self.x[:, self.names.index(name)]

    def digest(self):
        m = hashlib.sha256()
        for k, v in self.save_data().items():
            m.update(f"{k}:{v.shape}:{v.dtype.str}".encode())
            m.update(np.ascontiguousarray(v).view(np.uint8))
        return m.hexdigest()


def stamp(m, p):
    m.update(f"{p.shard}:{p.j}:{len(p.ids)}\n".encode())
    m.update(p.s["question"].encode())
    m.update(np.asarray(p.ids, "<i8").tobytes())


def measurements(part):
    check_seals(
        "KAPOK-INPUTS-PLAN",
        "KAPOK-RESPONSE",
        "KAPOK-INPUTS",
        "KAPOK-CORE",
        "KAPOK-" + part.upper() + "-BANK",
    )
    source = hashlib.sha256()

    def read():
        for (p, readers, roles), b in zip(aligned(part), stream(part), strict=True):
            stamp(source, p)
            yield (*features(p, readers, roles, b), b.support)

    n = 0
    for receipt, values in zip(table(f"kapok_{part}_bank"), chunks(read()), strict=True):
        check(source.hexdigest() == receipt["inputs"] and int(receipt["offset"]) == n)
        batch = Batch.make(values).validate()
        check(len(batch.x) == int(receipt["distinct"]) and len(values) == int(receipt["pages"]))
        n += len(values)
        yield receipt, batch
    check(n == SIZES[part])


def path(part, j):
    check(part in ("fit", "val"))
    return HOME / f"features-{part}-{j:04d}.npz"


def stored(part):
    check(part in ("fit", "val"))
    check_seals(
        "KAPOK-INPUTS-PLAN",
        "KAPOK-INPUTS",
        "KAPOK-" + part.upper() + "-FEATURES",
        "KAPOK-" + part.upper() + "-BANK",
    )
    for j, (r, b) in enumerate(
        zip(table("kapok_" + part + "_features"), table("kapok_" + part + "_bank"), strict=True)
    ):
        f = path(part, j)
        check(all(r[k] == b[k] for k in ("block", "offset", "pages", "distinct", "inputs")))
        check(
            j == int(r["block"]) and digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"])
        )
        with np.load(f) as z:
            fields = dict(z)
            fields["names"] = tuple(map(str, fields["names"]))
            batch = Batch(**fields).validate()
        check(len(batch.x) == int(r["distinct"]) and len(batch.ptr) == int(r["pages"]) + 1)
        check(batch.digest() == r["arrays"] and len(batch.names) == int(r["features"]))
        yield batch


def load(part):
    """Bound peak memory to a single full feature table plus one block."""
    size = sum(int(row["distinct"]) for row in table("kapok_" + part + "_bank"))
    n = SIZES[part]
    ptr = np.zeros(n + 1, "i")
    support = np.empty(size, "u2")
    outer = np.empty((size, 2), "i")
    a = 0
    for b in stored(part):
        if a == 0:
            names = b.names
            x = np.empty((size, len(names)), "f")
        check(names == b.names)
        i = ptr[a]
        z = i + len(b.x)
        x[i:z] = b.x
        support[i:z] = b.support
        outer[i:z] = b.outer
        ptr[a : a + len(b.ptr)] = b.ptr + i
        a += len(b.ptr) - 1
    check(a == n and ptr[-1] == size)
    return Batch(names, ptr, x, support, outer).validate()

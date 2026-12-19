"""Unmarked integer addresses shared between the two numerical environments."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .guten import check

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "tmp" / "heather"


def file(book, depth):
    return HOME / f"task_{int(book)}_{int(depth)}.npz"


def identity(*arrays):
    # Constant across numpy versions. All source arrays are little-endian integers.
    h = sha256()
    for x in arrays:
        v = np.ascontiguousarray(x)
        check(v.dtype.kind == "i")
        h.update(str((v.shape, v.dtype.str)).encode("ascii") + b"\0")
        h.update(memoryview(v).cast("B"))
    return h.hexdigest()


def trim(v, p, i):
    a, b = p[i : i + 2]
    return v[a:b]


@dataclass
class Prefix:
    ids: np.ndarray
    token: np.ndarray
    left: int
    count: int

    @property
    def right(self):
        return self.left + len(self.token)


@dataclass
class Bundle:
    ranks: np.ndarray
    keys: np.ndarray
    left: np.ndarray
    ptr: np.ndarray
    inputs: np.ndarray
    sections: np.ndarray
    positions: np.ndarray
    start: np.ndarray
    requests: np.ndarray
    ending: np.ndarray

    def task(self, i):
        return trim(self.requests, self.start, i)

    def prefix(self, j):
        token = trim(self.positions, self.sections, j)
        ids = trim(self.inputs, self.ptr, j)
        return Prefix(ids, token, int(self.left[j]), int(token.max() + 1))

    def association(self, j):
        q, p = np.nonzero(self.ranks == self.keys[j])
        check(len(q) >= 1 and len(q) == len(set(q)))
        return [(int(a), int(b)) for a, b in zip(q, p, strict=True)]

    def verify(self, expected=None):
        keys = self.keys
        check(self.ranks.ndim == 2 and np.array_equal(keys, np.unique(self.ranks)))
        check(len(self.left) == len(keys))
        check(all(len(set(row)) == len(row) for row in self.ranks))
        for p, a, n in (
            (self.ptr, self.inputs, len(keys)),
            (self.sections, self.positions, len(keys)),
            (self.start, self.requests, len(self.ranks) + 1),
        ):
            check(p.shape == (n + 1,) and p[0] == 0 and p[-1] == len(a) and (np.diff(p) > 0).all())
        seq = [self.ranks, *(self.task(i) for i in range(len(self.ranks) + 1))]
        for j in range(len(keys)):
            d = self.prefix(j)
            check(d.count > 0 and d.left >= 1 and d.right < len(d.ids))
            check(
                d.token.min() >= -1
                and np.array_equal(np.unique(d.token[d.token >= 0]), np.arange(d.count))
            )
            seq.extend((d.ids, d.token))
        for x in (self.inputs, self.requests, self.ending):
            check(len(x) > 0 and x.ndim == 1 and x.min() >= 0 and x.max() < 151643)
        if expected is not None:
            check(identity(*seq) == expected)
        return self

    def pilot(self):
        lengths = np.diff(self.ptr)
        ix = np.lexsort((self.keys, lengths))
        count = np.array([len(self.association(j)) for j in range(len(self.keys))])
        return list(dict.fromkeys(map(int, (ix[0], ix[len(ix) // 2], ix[-1], count.argmax()))))


def bundle(ranks, bank, tasks, answer):
    def ptr(xs):
        return np.cumsum([0, *map(len, xs)], dtype="i8")

    keys = np.unique(ranks)
    seq = [bank[k].ids for k in keys]
    token = [bank[k].token for k in keys]
    return Bundle(
        ranks.copy(),
        keys,
        np.array([bank[k].left for k in keys], "i"),
        ptr(seq),
        np.concatenate(seq),
        ptr(token),
        np.concatenate(token),
        ptr(tasks),
        np.concatenate(tasks),
        answer,
    ).verify()

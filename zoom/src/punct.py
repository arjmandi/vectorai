"""On-demand quotation coordinates, with and without bit packing."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_clauses import CAP
from .native import extension


def ids(z, upper):
    a = np.asarray(z)
    check(a.ndim == 1 and a.dtype.kind in "iu" and (a >= 0).all() and (a < upper).all())
    return np.ascontiguousarray(a, "i4")


def levels(shelf):
    return extension("punct").levels(shelf.chunks, shelf.ptr, shelf.begin, shelf.end)


def sample(m, base, shelf, keys):
    parts = tuple(
        np.ascontiguousarray(v, "i4") for v in (shelf.left, shelf.right, shelf.parent, shelf.ptr)
    )
    return m(base, *parts, ids(keys, len(shelf.left)), CAP)


@dataclass(frozen=True)
class Stream:
    shelf: object
    levels: np.ndarray
    hard: np.ndarray
    soft: np.ndarray

    @classmethod
    def build(cls, shelf):
        v = levels(shelf)
        return cls(shelf, v, (v >= 3).cumsum(dtype="i4"), (v > 0).cumsum(dtype="i4"))

    def sample(self, keys):
        return sample(extension("punct").dense, self.levels, self.shelf, keys)

    @property
    def bytes(self):
        return self.levels.nbytes + self.hard.nbytes + self.soft.nbytes


@dataclass(frozen=True)
class Column:
    data: object
    kind: str

    def __getitem__(self, key):
        h = self.data
        n = h.shelf.n
        a = ids(key, n + 1)
        if self.kind == "level":
            return extension("punct").peek(h.bits, h.shelf.ptr, a)
        check(self.kind in ("hard", "soft"))
        return extension("punct").counts(h.bits, h.prefix, a, n, self.kind == "hard")


@dataclass(frozen=True)
class Packed:
    shelf: object
    bits: np.ndarray
    prefix: np.ndarray

    @classmethod
    def restore(cls, shelf, bits):
        check(bits.dtype == np.dtype("uint64") and bits.shape == (shelf.n // 64 + 1, 2))
        check(bits.flags.c_contiguous)
        remain = (shelf.n + 1) % 64
        if remain:
            check(not (bits[-1] >> remain).any())
        pos = shelf.ptr
        mask = np.left_shift(np.uint64(1), np.asarray(pos % 64, "u8"))
        check((bits[pos // 64] & mask[:, None] != 0).all())
        return cls(shelf, bits, extension("punct").rank(bits))

    @classmethod
    def build(cls, shelf):
        return cls.restore(shelf, extension("punct").pack(levels(shelf)))

    @property
    def levels(self):
        return Column(self, "level")

    @property
    def hard(self):
        return Column(self, "hard")

    @property
    def soft(self):
        return Column(self, "soft")

    def sample(self, keys):
        return sample(extension("punct").packed, self.bits, self.shelf, keys)

    @property
    def bytes(self):
        return self.bits.nbytes + self.prefix.nbytes

"""Label-free sets of compatible outcomes for exact, possibly repeated quotations."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .guten import WORD, check
from .native import extension


@dataclass(frozen=True)
class Inventory:
    bits: np.ndarray
    n: int
    states: int
    valid: int
    pieces: int
    letters: int

    def flags(self):
        return np.unpackbits(self.bits.view(np.uint8), axis=1, bitorder="little")[:, : self.n]

    def found(self, vector):
        v = np.asarray(vector)
        check(v.shape == (self.n,) and np.all((v == 0) | (v == 1)))
        field = np.zeros(self.bits.shape[1] * 64, np.uint8)
        field[: self.n] = v
        x = np.packbits(field, bitorder="little").view("<u8")
        return bool(np.any((self.bits == x).all(1)))


def inventory(documents):
    n = len(documents)
    check(0 < n <= 8192 and np.little_endian)
    keys = {}
    for i, parts in enumerate(documents):
        for text in parts:
            check(isinstance(text, str))
            if text:
                keys[text] = keys.get(text, 0) | (1 << i)
    w = (n + 63) // 64
    raw = b"".join(k.to_bytes(w * 8, "little") for k in keys.values())
    table = np.frombuffer(raw, "<u8").reshape(len(keys), w)
    bits, states, valid = extension("acacia").membership(list(keys), table)
    letters = sum(len(x) for x in keys)
    check(0 <= valid < states <= 2 * (letters + len(keys)) + 1)
    check(not bits[0].any() and len(bits) <= valid + 1 and bits[1:].any(axis=1).all())
    return Inventory(bits, n, states, valid, len(keys), letters)


def documents(shelf, views):
    # Lowercasing a piece in isolation can change both characters and positions.
    @lru_cache(maxsize=None)
    def source(j):
        s = shelf.chunks[j].lower()
        at = list(WORD.finditer(s))
        check(len(at) == shelf.ptr[j + 1] - shelf.ptr[j])
        return s, at

    @lru_cache(maxsize=None)
    def cuts(a, b):
        check(0 <= a < b <= shelf.n)
        j = int(np.searchsorted(shelf.ptr, a, side="right") - 1)
        parts = []
        while a < b:
            v = min(b, int(shelf.ptr[j + 1]))
            offset = int(shelf.ptr[j])
            text, at = source(j)
            parts.append(text[at[a - offset].start() : at[v - offset - 1].end()])
            a = v
            j += 1
        return tuple(parts)

    return tuple(tuple(s for a, b in view for s in cuts(a, b)) for view in views)


def brute(documents):
    """Independent enumeration for short tests, including nonempty substrings with whitespace."""
    hits = {}
    for i, view in enumerate(documents):
        for text in view:
            for a in range(len(text)):
                for b in range(a + 1, len(text) + 1):
                    s = text[a:b]
                    if s.strip():
                        hits[s] = hits.get(s, 0) | (1 << i)
    return {0, *hits.values()}

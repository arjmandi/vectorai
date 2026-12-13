"""Finite alphabets make the shared field table small. Token positions remain ordered."""

import itertools
from functools import lru_cache

import numpy as np

from .field import ROOT, exact_root, load, neural_root
from .values import invert


def cases(n):
    k = 2**n
    levels = np.linspace(-1, 1, k, dtype="f")
    return levels[np.array(list(itertools.product(range(k), repeat=4)), int)]


@lru_cache(maxsize=32)
def table(n=3, r=33, method="learned"):
    p = cases(n)
    if method == "exact":
        return exact_root(p)
    if method == "identity":
        return p[:, 0]
    return neural_root(load(), p, r)


def index(c, n):
    # The boundary convention is periodic over the whole narrative.
    a = c.astype(np.uint16)
    return (
        (((a << n) + np.roll(a, 1, axis=0)) << (2 * n))
        + (np.roll(a, -1, axis=0) << n)
        + np.roll(a, -2, axis=0)
    )


def token_read(codes, n=3, r=33, method="learned"):
    return table(n, r, method)[index(codes, n)]


def pack(codes, n):
    shifts = np.arange(n, dtype="u1")
    return np.packbits((codes[:, :, None] >> shifts) & 1, bitorder="little")


def unpack(blob, n, d):
    bits = np.unpackbits(blob, bitorder="little")
    return (bits.reshape(-1, d, n) @ (1 << np.arange(n, dtype="u1"))).astype("u1")


def lexical_read(book, bits=64, r=33):
    with np.load(ROOT / f"output/{book}-lexical.npz") as data:
        raw = data["bits"].copy()
        offsets = data["offsets"].astype(int)
    flags = np.unpackbits(raw.view("u1"), bitorder="little").reshape(-1, 64)
    decoded = (token_read(flags, 1, r) > 0).astype("u1")
    newbits = np.packbits(decoded, bitorder="little").view("<u8")
    shared = np.load(ROOT / "output/lexicon.npy")
    return invert(newbits, shared, bits), offsets

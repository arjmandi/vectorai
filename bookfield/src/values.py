"""Complementary exact and embedding-derived value channels, independent of the source."""

import numpy as np
import zstandard as zstd

from .field import ROOT
from .memory import rotation, unit


def valuepath(book, kind):
    return ROOT / "output" / f"{book}-{kind}.npz"


def fingerprints(vocab):
    # The dictionary is an attribute of the frozen tokenizer model. No book data.
    v = unit(vocab)
    return (
        np.packbits((v - v.mean(0)) @ rotation()[:, :64] > 0, axis=1, bitorder="little")
        .copy()
        .view("<u8")
        .ravel()
    )


def serialise(book, ids, lengths, vocab):
    offsets = np.r_[0, np.cumsum(lengths)].astype("<u4")
    assert int(offsets[-1]) == len(ids)
    delta = np.diff(ids.astype("<u2"), prepend=np.uint16(0))
    data = zstd.ZstdCompressor(level=10).compress(delta.tobytes())
    np.savez(valuepath(book, "exact"), offsets=offsets, differences=np.frombuffer(data, "u1"))
    table = fingerprints(vocab)
    # Compute from each input token vector. This is equivalent to an encoding lookup.
    x = unit(vocab[ids])
    bits = (
        np.packbits((x - unit(vocab).mean(0)) @ rotation()[:, :64] > 0, axis=1, bitorder="little")
        .copy()
        .view("<u8")
        .ravel()
    )
    assert np.array_equal(bits, table[ids])
    np.savez(valuepath(book, "lexical"), offsets=offsets, bits=bits)


def invert(bits, table, n):
    if not 1 <= n <= 64:
        raise ValueError("1 to 64 bits required")
    mask = np.uint64((1 << n) - 1)
    keys, ids = np.unique(table & mask, return_index=True)
    loc = np.searchsorted(keys, bits & mask)
    return ids[loc].astype("<u2")


def load_values(book, kind="exact", n=64, vocab=None):
    with np.load(valuepath(book, kind), allow_pickle=False) as z:
        offsets = z["offsets"].astype(int)
        if kind == "exact":
            raw = zstd.ZstdDecompressor().decompress(z["differences"].tobytes())
            ids = np.cumsum(np.frombuffer(raw, "<u2"), dtype="<u2")
        else:
            ids = invert(z["bits"], fingerprints(vocab), n)
    return ids, offsets


def decode(ids, offsets, anchor, tok):
    return tok.decode(
        ids[offsets[anchor] : offsets[anchor + 1]].tolist(), clean_up_tokenization_spaces=True
    )

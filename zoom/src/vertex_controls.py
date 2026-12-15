"""Higher-rate reference storing one quantized residual for every original vector."""

import struct

import numpy as np

from .vertex_bits import grid_read, grid_write, open_seal, seal
from .vertex_data import D
from .vertex_support import checked, checked_ptr

HEAD = struct.Struct("<8sII32s32s")


def full_packet(x, ptr, atlas, tree, source):
    """Direct two-bit residual comparison. All positions, including markers."""
    x = checked(x)
    ptr = checked_ptr(ptr, len(x), 3)
    if len(source) != 32:
        raise ValueError("Check fingerprint")
    centers = tree.small.reshape(-1, D)
    if not np.array_equal(atlas.table[: len(centers)], centers) or len(centers) >= len(atlas.table):
        raise ValueError("Wrong residual dictionary")
    if np.any(atlas.table[len(centers)]):
        raise ValueError("The zero center is missing")
    codes = []
    payload = []
    for j in range(0, len(x), 32768):
        block = x[j : j + 32768] - atlas.anchor
        label, dist = tree.assign(block)
        # Permit a zero center as an alternative, especially for special tokens.
        label[np.einsum("ij,ij->i", block, block) < dist] = len(centers)
        rest = block - atlas.table[label]
        raw, _ = grid_write(rest, 2)
        payload.append(raw)
        codes.append(label.astype("<u2").tobytes())
    n = len(x)
    g = len(ptr) - 1
    head = HEAD.pack(b"VRESID01", n, g, atlas.key, source)
    raw = seal(head + np.diff(ptr).astype("<u2").tobytes() + b"".join(codes) + b"".join(payload))
    if len(raw) != HEAD.size + 32 + 2 * g + 28 * n:
        raise ArithmeticError("Residual packet size")
    return raw


def decode(raw, atlas, expected):
    r = open_seal(raw)
    magic, n, g, binding, source = HEAD.unpack(r.take(HEAD.size))
    if (
        magic != b"VRESID01"
        or not 1 <= g <= 65535
        or not 3 * g <= n <= 300 * g
        or len(raw) != HEAD.size + 32 + 2 * g + 28 * n
        or binding != atlas.key
        or source != expected
    ):
        raise ValueError("Bad residual envelope")
    lengths = r.array("<u2", g)
    if lengths.min() < 3 or lengths.max() > 300 or int(lengths.sum()) != n:
        raise ValueError("Invalid residual lengths")
    ptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    label = r.array("<u2", n)
    if label.max() >= len(atlas.table):
        raise ValueError("Invalid centroid")
    x = np.empty((n, D), "f")
    for j in range(0, n, 32768):
        sl = slice(j, j + 32768)
        x[sl] = atlas.anchor + atlas.table[label[sl]] + grid_read(r, len(label[sl]), 2)
    r.finish()
    return checked(x), ptr

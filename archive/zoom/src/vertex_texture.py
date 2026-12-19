"""A signed per-incidence residual along globally learned context axes."""

import struct

import numpy as np

from .vertex_bits import Source
from .vertex_data import D

STEP = struct.Struct("<f")
DEFAULT = 24576


def shape(width):
    # Width includes the displacement and, when needed, the amplitude byte.
    if width == 0:
        return 0, 0
    if width == 1:
        return 0, 0
    if 3 <= width <= 14:
        return (width - 2) * 8, 1
    if width == 26:
        return D, 2
    raise ValueError("Invalid context rate")


def overhead(width):
    m, _ = shape(width)
    return STEP.size * (int(width > 0) + int(m > 0))


def bytes_needed(n, width):
    return int(n) * width + overhead(width)


def direction_codes(d, atlas, width):
    m, k = shape(width)
    s = atlas.tangent[:m]
    w = d @ atlas.context[:, :m]
    # Whiten before selecting the signed labels. Recover the optimal common
    # scale in the original metric once the labels have been chosen.
    if k == 1:
        indices = (w >= 0).astype("u1")
        approximants = (indices.astype("f") - 0.5) * s
    else:
        z = w / s
        step = np.sqrt((z * z).mean(axis=1, keepdims=True))
        for _ in range(5):
            indices = np.clip(np.rint(z / np.maximum(step, 1e-10) + 1.5), 0, 3).astype("u1")
            approximants = (indices.astype("f") - 1.5) * s
            step = (w * approximants).sum(1, keepdims=True) / (approximants * approximants).sum(
                1, keepdims=True
            )
    amplitude = (w * approximants).sum(1) / (approximants * approximants).sum(1)
    planes = [np.packbits((indices >> i) & 1, axis=1, bitorder="little") for i in range(k)]
    return np.concatenate(planes, axis=1), amplitude


def residual(packed, amplitude, atlas, width):
    m, k = shape(width)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    if k == 1:
        digits = bits.astype("f") - 0.5
    else:
        digits = (bits[:, :m] + 2 * bits[:, m:]).astype("f") - 1.5
    coords = digits * atlas.tangent[:m] * amplitude[:, None]
    return coords @ atlas.context[:, :m].T


def write_words(data, centers, atlas, width, gain=0.78):
    """Emit the refinement stream. All per-row corrections include base rounding."""
    m, _ = shape(width)
    if not width:
        return b""
    n = len(data.slots)
    start = np.arange(0, n, DEFAULT)
    raw = []
    if m:
        compressed = np.empty((n, width - 2), "u1")
        norm = np.empty(n, "f")
        for a in start:
            j = slice(a, a + DEFAULT)
            d = data.individual[j] - centers[data.slots[j]]
            compressed[j], norm[j] = direction_codes(d, atlas, width)
        top = float(np.max(norm))
        if not np.isfinite(top) or top > 128 or norm.min() < 0:
            raise ValueError("Invalid amplitude")
        scale = np.float32(max(top / 255.0, 1e-12))
        sizes = np.clip(np.rint(norm / scale), 0, 255).astype("u1")
        raw.extend((STEP.pack(scale), sizes.tobytes(), compressed.tobytes()))
        amplitude = sizes.astype("f") * scale
    normal = data.vectors + atlas.anchor
    dot = normal @ atlas.axis
    normal[dot < 0.2] = atlas.axis
    normal /= (normal @ atlas.axis)[:, None]
    correction = np.empty(n, "f")
    for a in start:
        j = slice(a, a + DEFAULT)
        d = data.individual[j] - centers[data.slots[j]]
        if m:
            d -= residual(compressed[j], amplitude[j], atlas, width)
        correction[j] = gain * np.einsum("ij,ij->i", d, normal[data.slots[j]])
    max_abs = float(np.max(np.abs(correction)))
    if not np.isfinite(max_abs) or max_abs > 8:
        raise ValueError("Invalid displacement")
    step = np.float32(max(max_abs / 127.0, 1e-12))
    bias = np.clip(np.rint(correction / step), -127, 127).astype("i1")
    raw.extend((STEP.pack(step), bias.tobytes()))
    out = b"".join(raw)
    if len(out) != bytes_needed(n, width):
        raise ArithmeticError("Refinement budget")
    return out


class Texture:
    def __init__(self, record, n, width):
        m, _ = shape(width)
        self.width = width
        self.n = n
        if n < 1 or len(record) != bytes_needed(n, width):
            raise ValueError("Wrong residual record")
        r = Source(record)
        if m:
            self.scale = float(r.array("<f4", 1)[0])
            self.amplitude = r.array("u1", n)
            self.packed = r.array("u1", n * (width - 2)).reshape(n, width - 2)
            if not 0 < self.scale <= 1:
                raise ValueError("Invalid context scale")
        if width:
            self.step = float(r.array("<f4", 1)[0])
            self.signed = r.array("i1", n)
            if not 0 < self.step <= 1:
                raise ValueError("Invalid offset scale")
        r.finish()

    def offsets(self, j):
        return self.signed[j].astype("f") * np.float32(self.step)

    def decode(self, j, atlas):
        if not self.width:
            count = len(range(*j.indices(self.n))) if isinstance(j, slice) else len(j)
            return np.zeros((count, D), "f")
        out = self.offsets(j)[:, None] * atlas.axis
        if self.width >= 3:
            amplitude = self.amplitude[j].astype("f") * np.float32(self.scale)
            out += residual(self.packed[j], amplitude, atlas, self.width)
        return out

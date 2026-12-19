"""A byte-accounted variable-rate spherical code and incidence stream."""

import struct
import zlib
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .vertex_data import D

STEP = D // 8
RMS = np.array([0, 1.59, 0.99, 0.60, 0.34, 0.19, 0.104, 0.054, 0.028])
INCIDENCE = struct.Struct("<B")


@dataclass
class Source:
    raw: bytes
    at: int = 0

    def take(self, n):
        if not isinstance(n, (int, np.integer)) or n < 0 or self.at + int(n) > len(self.raw):
            raise ValueError("Short record")
        start = self.at
        self.at += int(n)
        return self.raw[start : self.at]

    def array(self, kind, n):
        a = np.frombuffer(self.take(int(n) * np.dtype(kind).itemsize), dtype=kind)
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError("Invalid stored number")
        return a

    def finish(self):
        if self.at != len(self.raw):
            raise ValueError("Trailing bytes")


def seal(raw):
    return raw + sha256(raw).digest()


def open_seal(raw):
    if len(raw) < 32 or sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("Checksum error")
    return Source(raw[:-32])


def enumerable(total, types, groups, slots):
    """One sorted list per paragraph, including zero-length lists."""
    if (
        not 0 < total < 65536
        or not 0 < types < 65536
        or groups.ndim != 1
        or groups.dtype.kind not in "iu"
        or not 0 < len(groups) <= 8388608
        or slots.dtype.kind not in "iu"
        or slots.shape != groups.shape
        or groups.min() < 0
        or groups.max() >= total
        or slots.min() < 0
        or slots.max() >= types
    ):
        raise ValueError("Invalid layout")
    g = groups.astype(np.int64)
    t = slots.astype(np.int64)
    if np.min(np.diff(g * 65536 + t), initial=1) < 1:
        raise ValueError("Unsorted or repeated slot")
    count = np.bincount(g, minlength=total)
    if count.max() > 300:
        raise ValueError("Paragraph too long")
    return count, g, t


def pack_edges(total, types, groups, slots):
    lengths, g, v = enumerable(total, types, groups, slots)
    d = np.diff(v, prepend=0)
    first = np.r_[True, np.diff(g) != 0]
    d[first] = v[first]
    options = []
    for mode, ids in enumerate((v, d)):
        a = np.r_[lengths, ids].astype("<u2")
        block = a.view(np.uint8).reshape(-1, 2)
        for k, body in enumerate((block, block.T)):
            options.append(INCIDENCE.pack(2 * mode + k) + zlib.compress(body.tobytes(), level=6))
    return min(options, key=len)


def unpack_edges(record, total, types, edges):
    if (
        not 0 < total < 65536
        or not 0 < types < 65536
        or not 0 < edges <= min(8388608, total * 300)
        or not record
        or record[0] > 3
    ):
        raise ValueError("Invalid paragraph counts")
    size = int(total + edges) * 2
    z = zlib.decompressobj()
    try:
        # An erroneous stream must not inflate beyond its declared length.
        body = z.decompress(record[1:], size + 1)
    except zlib.error as exc:
        raise ValueError("Corrupt incidence stream") from exc
    if len(body) != size or not z.eof or z.unused_data or z.unconsumed_tail:
        raise ValueError("Bad incidence length")
    mode = record[0]
    if mode & 1:
        body = np.frombuffer(body, "u1").reshape(2, -1).T.tobytes()
    a = np.frombuffer(body, "<u2").astype(np.int64)
    n = a[:total]
    if n.sum() != edges or n.max() > 300:
        raise ValueError("Bad paragraph counts")
    g = np.repeat(np.arange(total, dtype="i"), n)
    v = a[total:]
    if mode & 2:
        prefix = np.r_[0, np.cumsum(v, dtype=np.int64)]
        v = prefix[1:] - prefix[np.cumsum(n) - n][g]
    enumerable(total, types, g, v)
    return g, v.astype("i")


def widths(n, bits):
    if isinstance(bits, (int, np.integer)):
        bits = np.full(n, bits, np.int32)
    if bits.shape != (n,) or bits.dtype.kind not in "iu" or bits.min() < 0 or bits.max() > 8:
        raise ValueError("Invalid widths")
    return bits.astype("u1")


def fit_levels(x, k):
    """Symmetric grid with a least-squares scale per row. Explicit half rounding."""
    if (
        not 1 <= k <= 8
        or x.ndim != 2
        or x.shape[1] != D
        or not np.isfinite(x).all()
        or np.max(np.abs(x), initial=0) > 256
    ):
        raise ValueError("Check code inputs")
    r = ((1 << k) - 1) / 2
    scale = np.sqrt((x * x).mean(1, keepdims=True)) * RMS[k]
    for _ in range(6):
        signed = np.clip(np.rint(x / np.maximum(scale, 1e-14) + r), 0, 2 * r) - r
        scale = np.sum(signed * x, axis=1, keepdims=True) / np.sum(
            signed * signed, axis=1, keepdims=True
        )
    scale = scale.astype("<f2")
    ids = np.clip(np.rint(x / np.maximum(scale.astype(float), 1e-14) + r), 0, 2 * r)
    return ids.astype("u1"), scale.ravel()


def bits_write(ids, k):
    if k == 8:
        return ids.tobytes()
    mask = (ids[:, :, None] >> np.arange(k, dtype="u1")) & 1
    return np.packbits(mask.ravel(), bitorder="little").tobytes()


def bits_read(raw, k):
    if k == 8:
        return np.frombuffer(raw, "u1").reshape(-1, D)
    bits = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, D, k)
    return np.sum(bits << np.arange(k, dtype="u1"), axis=2, dtype="u1")


def grid_write(x, bits):
    """Return decoded values as well, so every subsequent fit sees all rounding."""
    a = np.asarray(x, dtype=np.float64)
    if not len(a) or a.shape != (len(a), D) or not np.isfinite(a).all():
        raise ValueError("Bad quantization array")
    w = widths(len(a), bits)
    s = np.zeros(len(a), "<f2")
    y = np.zeros(a.shape, np.float32)
    raw = []
    for k in range(1, 9):
        j = np.flatnonzero(w == k)
        if len(j):
            ids, scale = fit_levels(a[j], k)
            raw.append(bits_write(ids, k))
            s[j] = scale
            y[j] = (ids.astype("f") - ((1 << k) - 1) / 2) * scale.astype("f")[:, None]
    return s.tobytes() + b"".join(raw), y


def grid_read(reader, n, bits):
    w = widths(n, bits)
    s = reader.array("<f2", n).astype("f")
    if s.min() < 0 or np.any(s[w == 0] != 0):
        raise ValueError("Bad row scale")
    x = np.zeros((n, D), np.float32)
    for k in range(1, 9):
        j = np.flatnonzero(w == k)
        if len(j):
            ids = bits_read(reader.take(len(j) * k * STEP), k)
            x[j] = (ids.astype("f") - ((1 << k) - 1) / 2) * s[j, None]
    return x


def distribute(weights, units, maximum=8):
    """Spend one bit per coordinate at a time using a diminishing priority."""
    if (
        weights.ndim != 1
        or len(weights) < 1
        or weights.min() < 0
        or not np.isfinite(weights).all()
        or not 1 <= maximum <= 8
        or not isinstance(units, (int, np.integer))
        or units < 0
    ):
        raise ValueError("Bad bit allocation")
    n = len(weights)
    priorities = weights[:, None] * np.power(0.36, np.arange(maximum))
    # Stable row-major order assigns cheaper rungs first at equal priority.
    which = np.argsort(-priorities.ravel(), kind="stable")[:units]
    return np.bincount(which // maximum, minlength=n).astype("u1")


def spherical_write(x, initial, axis, bits, pole, alpha):
    """Preserve the component toward a chosen per-row local direction."""
    if (
        x.ndim != 2
        or x.shape != initial.shape
        or x.shape[1] != D
        or axis.shape != (D,)
        or pole.shape != (D,)
        or not np.isclose(np.linalg.norm(axis), 1.0, atol=1e-5)
        or not 0 <= alpha <= 2
    ):
        raise ValueError("Invalid projection")
    diff = x.astype(float) - initial
    unit = axis.astype(float)
    tangent = diff - (diff @ unit)[:, None] * unit
    rec, approx = grid_write(tangent, bits)
    directions = pole.astype(float) + alpha * x.astype(float)
    dot = directions @ unit
    # Fall back to the training mean if the chosen direction is nearly orthogonal.
    directions[dot < 0.2] = unit
    correction = np.einsum("ij,ij->i", diff - approx, directions) / (directions @ unit)
    if not np.isfinite(correction).all() or np.max(np.abs(correction)) > 8:
        raise ValueError("Unstable direction")
    correction = correction.astype("<f2")
    y = initial.astype("f") + approx + correction.astype("f")[:, None] * axis
    return rec + correction.tobytes(), y


def spherical_read(reader, initial, axis, bits):
    v = grid_read(reader, len(initial), bits)
    correction = reader.array("<f2", len(initial)).astype("f")
    return initial.astype("f") + v + correction[:, None] * axis

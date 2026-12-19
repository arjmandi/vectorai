"""Portable records. No reference data, learned priors, I/O or test-set constants."""

import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"VDE1"
HEADER = struct.Struct("<4sBBBBHHHHIIII")
KINDS = ("mean", "flow", "tanh", "sine", "affine", "reduced", "kv", "kvsvd", "vq", "shared", "svd")


@dataclass(frozen=True)
class Spec:
    kind: str
    bits: int
    groups: int
    d: int
    p: int
    m: int
    sites: int
    rank: int = 0
    variant: int = 0

    def __post_init__(self):
        if self.kind not in KINDS or self.bits not in range(1, 17) or self.groups not in (1, 12):
            raise ValueError("Invalid record schema")
        if not (1 <= self.d <= 256 and 1 <= self.p <= 256 and 0 < self.sites < 2**24):
            raise ValueError("Invalid record geometry")
        if self.groups == 12 and self.sites != self.groups:
            raise ValueError("Head count mismatch")
        if self.kind == "flow" and self.m < self.d:
            raise ValueError("Not enough state channels")
        if self.variant != 0:
            raise ValueError("Unknown format option")


def packed_bytes(count, bits):
    return (count * bits + 7) // 8


def pack(values, bits):
    arr = np.asarray(values).ravel()
    if arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() >= 1 << bits:
        raise ValueError("Code exceeds declared unsigned width")
    if bits == 8:
        return arr.astype("u1").tobytes()
    if bits == 4:
        a = np.zeros((len(arr) + 1) // 2, dtype="u1")
        a[:] = arr[::2]
        a[: len(arr) // 2] |= arr[1::2].astype("u1") << 4
        return a.tobytes()
    shifts = np.arange(bits, dtype=np.uint16)
    return np.packbits((arr[:, None].astype(np.uint16) >> shifts) & 1, bitorder="little").tobytes()


def unpack(data, count, bits):
    v = np.frombuffer(data, np.uint8)
    if len(v) != packed_bytes(count, bits):
        raise ValueError("Wrong packed length")
    rem = (count * bits) % 8
    if rem != 0 and v[-1] >> rem:
        raise ValueError("Nonzero unused bits")
    if bits == 8:
        return v
    if bits == 4:
        codes = np.empty(len(v) * 2, dtype=np.uint8)
        codes[::2], codes[1::2] = v & 15, v >> 4
        return codes[:count]
    a = np.unpackbits(v, bitorder="little", count=count * bits).reshape(count, bits)
    return a @ (1 << np.arange(bits, dtype=np.uint16))


def half(x):
    a = np.asarray(x).astype("<f2")
    if not np.all(np.isfinite(a)):
        raise ValueError("Cannot store a non-finite value")
    return a.tobytes()


def qsize(rows, width, bits):
    return rows * 2 + packed_bytes(rows * width, bits)


def quantize(x, bits):
    """Symmetric rows. Scales are rounded to the exact on-wire half first."""
    if not 2 <= bits <= 8:
        raise ValueError("Expected 2..8 bits")
    maximum = (1 << (bits - 1)) - 1
    scale = (
        np.maximum(np.max(np.abs(x), axis=-1, keepdims=True) / maximum, 2.0**-24)
        .astype("<f2")
        .astype(np.float64)
    )
    code = np.clip(np.rint(x / scale), -maximum, maximum).astype(np.int32)
    return half(scale) + pack(code + maximum, bits), code * scale


def seal(spec, chunks, cap):
    body = b"".join(chunks)
    fields = (
        MAGIC,
        KINDS.index(spec.kind),
        spec.bits,
        spec.variant,
        0,
        spec.groups,
        spec.d,
        spec.p,
        spec.m,
        spec.sites,
        spec.rank,
        len(body),
    )
    prefix = HEADER.pack(*fields, 0)[:-4]
    checksum = zlib.crc32(body, zlib.crc32(prefix))
    record = HEADER.pack(*fields, checksum) + body
    if len(record) > cap:
        raise ValueError(f"{len(record)} bytes > {cap} cap")
    return record.ljust(cap, b"\0")


class Payload:
    def __init__(self, data):
        if len(data) < HEADER.size:
            raise ValueError("Truncated header")
        magic, kind, bits, opt, zero, g, d, p, m, n, rank, length, crc = HEADER.unpack_from(data)
        if magic != MAGIC or zero or kind >= len(KINDS):
            raise ValueError("Unknown format")
        self.used = HEADER.size + length
        if self.used > len(data) or any(data[self.used :]):
            raise ValueError("Invalid size or nonzero padding")
        self.body = data[HEADER.size : self.used]
        if zlib.crc32(self.body, zlib.crc32(data[: HEADER.size - 4])) != crc:
            raise ValueError("Damaged record")
        self.spec = Spec(KINDS[kind], bits, g, d, p, m, n, rank, opt)
        self.pos = 0

    def take(self, n):
        if self.pos + n > len(self.body):
            raise ValueError("Truncated payload")
        self.pos += n
        return self.body[self.pos - n : self.pos]

    def array(self, *shape):
        n = int(np.prod(shape))
        result = np.frombuffer(self.take(2 * n), dtype="<f2").reshape(shape).astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Invalid binary16 data")
        return result

    def codes(self, count, bits=None):
        bits = self.spec.bits if bits is None else bits
        return unpack(self.take(packed_bytes(count, bits)), count, bits)

    def weights(self, *shape):
        scale = self.array(*shape[:-1], 1)
        k = (1 << (self.spec.bits - 1)) - 1
        code = self.codes(int(np.prod(shape))).reshape(shape).astype(np.int32) - k
        if np.any(scale <= 0) or np.any(code > k):
            raise ValueError("Invalid symmetric code")
        return scale * code

    def done(self):
        if self.pos != len(self.body):
            raise ValueError("Unread bytes in record")


def grid(n, p):
    """Public position coordinates with no text dependence apart from length."""
    if p % 2 or n < p + 2:
        raise ValueError("Invalid Fourier grid")
    rng = np.random.default_rng(85531)
    freq = np.r_[1, rng.choice(np.arange(2, n // 2), size=p // 2 - 1, replace=False)]
    phase = (np.arange(n, dtype=np.float64)[:, None] + 0.5) * (2 * np.pi / n) * freq
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=1)[None]


def linear(x, matrix):
    """[batch, sites, in] times [groups, out, in] with either shared or per-head maps."""
    if matrix.shape[0] == 1:
        return x @ matrix[0].T
    return (x.transpose(1, 0, 2) @ matrix.transpose(0, 2, 1)).transpose(1, 0, 2)


def flow_field(h, a, drive, mode="full"):
    f = drive - 0.7 * h
    if mode == "drive":
        return f
    if mode not in ("full", "no_space", "no_feedback"):
        raise ValueError("Unknown ablation")
    f = f + 0.17 * (np.roll(h, 1, -1) - np.roll(h, -1, -1))
    g = h
    if mode != "no_space":
        left, right = np.roll(h, 1, 1), np.roll(h, -1, 1)
        f = f + 0.09 * (left - right)
        g = h + 0.25 * left - 0.125 * right
    if mode != "no_feedback":
        f = f + linear(np.tanh(g), a)
    return f


STEPS = 8


def integrate(a, drive, mode="full"):
    """Same fixed RK4 on [0,1] for every flow record."""
    h = np.zeros_like(drive)
    ds = 1.0 / STEPS
    for _ in range(STEPS):
        k1 = flow_field(h, a, drive, mode)
        k2 = flow_field(h + 0.5 * ds * k1, a, drive, mode)
        k3 = flow_field(h + 0.5 * ds * k2, a, drive, mode)
        k4 = flow_field(h + ds * k3, a, drive, mode)
        h = h + ds / 6 * (k1 + 2 * (k2 + k3) + k4)
    return h


def coordinates(spec, q):
    if spec.groups == 1:
        if q is not None:
            raise ValueError("Positional records cannot take query features")
        return grid(spec.sites, spec.p)
    if q is None or q.ndim != 3 or q.shape[1:] != (spec.sites, spec.p):
        raise ValueError("Need one query row per head")
    return q


def read_flow(data, q):
    r = Payload(data)
    s = r.spec
    if s.kind != "flow":
        raise ValueError("Need a field record")
    a = r.weights(s.groups, s.m, s.m)
    b = r.weights(s.groups, s.m, s.p)
    bias = r.array(s.groups, s.m)
    r.done()
    return a, linear(coordinates(s, q), b) + bias


def restore(data, q=None, *, dictionary=None, mode="full"):
    """Restore a solution or static approximation solely from declared inputs."""
    r = Payload(data)
    s = r.spec
    g, m, p, d, k, n = s.groups, s.m, s.p, s.d, s.rank, s.sites
    if s.kind != "flow" and mode != "full":
        raise ValueError("Ablation is defined only for the flow")
    if (dictionary is None) != (s.kind != "shared"):
        raise ValueError("Only shared VQ uses a public dictionary")
    if s.kind == "flow":
        a, drive = read_flow(data, q)
        return integrate(a, drive, mode)[..., :d]
    x = coordinates(s, q)
    if s.kind == "mean":
        y = np.broadcast_to(r.array(g, d), (*x.shape[:2], d))
    elif s.kind == "affine":
        y = linear(x, r.weights(g, d, p)) + r.array(g, d)
    elif s.kind == "reduced":
        z = linear(x, r.weights(g, m, p))
        y = linear(z, r.weights(g, d, m)) + r.array(g, d)
    elif s.kind in ("sine", "tanh"):
        z = linear(x, r.weights(g, m, p)) + r.array(g, m)
        h = np.tanh(z) if s.kind == "tanh" else np.sin(z)
        y = linear(h, r.weights(g, d, m)) + r.array(g, d)
    elif s.kind in ("kv", "kvsvd"):
        if s.kind == "kv":
            pairs = np.concatenate([r.weights(g, m, p), r.weights(g, m, d)], axis=-1)
        else:
            pairs = r.weights(g, m, k) @ r.weights(g, k, p + d) + r.array(g, 1, p + d)
        logmass = r.array(g, m)
        a = linear(x, pairs[:, :, :p]) / np.sqrt(p) + logmass
        a -= a.max(axis=-1, keepdims=True)
        a = np.exp(a)
        y = linear(a / a.sum(axis=-1, keepdims=True), pairs[:, :, p:].transpose(0, 2, 1))
    elif s.kind in ("vq", "shared"):
        if s.kind == "shared":
            if dictionary.shape != (m, d):
                raise ValueError("Missing or wrong public dictionary")
            table = dictionary
        else:
            table = r.weights(m, d) if s.bits != 16 else r.array(m, d)
        y = table[r.codes(n, k)][None]
    elif s.kind == "svd":
        mean, basis, scale = r.array(d), r.array(m, d), r.array(m, 1)
        codes = r.codes(n * m).reshape(m, n)
        y = ((codes - ((1 << s.bits) - 1) * 0.5) * scale).T @ basis + mean
        y = y[None]
    else:
        raise ValueError("Unimplemented record schema")
    r.done()
    return y

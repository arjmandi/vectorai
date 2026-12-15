"""A finite address record. Scores use only this volume, a shared table and a fresh question."""

import hashlib
import struct
import zlib
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, idct

from .bearings import boundaries

CAP = 399_360
BITS = (2, 4, 8, 16)
MODES = ("none", "mean", "max", "tilt")
PREFIX = struct.Struct("<8sIIBBHI32s")
MAGIC = b"VZADDR01"
HEADER = PREFIX.size + 32
LIMIT = 16_777_216


def unit(x):
    y = np.asarray(x, dtype=np.float64)
    if y.ndim != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError("Invalid direction matrix")
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.0e-15)


def frequencies(ids, ptr, vocab):
    if not 0 < vocab <= 65536 or ids.ndim != 1 or ids.dtype.kind not in "ui":
        raise ValueError("Check token codes and vocabulary")
    ptr = boundaries(ptr, len(ids))
    if ids.min() < 0 or ids.max() >= vocab or len(ptr) > 65536:
        raise ValueError("Code outside dictionary or too many passages")
    out = np.zeros(vocab, dtype="<u2")
    for a, b in zip(ptr[:-1], ptr[1:], strict=True):
        out[np.unique(ids[a:b])] += 1
    return out


@dataclass(frozen=True)
class Shared:
    table: np.ndarray
    query: np.ndarray
    dual: np.ndarray

    def __post_init__(self):
        d = self.table.shape[-1]
        if (
            self.table.ndim != 2
            or not 1 <= len(self.table) <= 65536
            or d < 8
            or d > 4096
            or d % 8
            or self.query.shape != (d, d)
            or self.dual.shape != (d, d)
            or not all(np.isfinite(x).all() for x in (self.table, self.query, self.dual))
            or self.table.dtype != np.dtype("<f2")
            or any(t.dtype != np.dtype("<f4") for t in (self.query, self.dual))
        ):
            raise ValueError("Unexpected shared array format")

    @property
    def width(self):
        return self.query.shape[0]

    def digest(self):
        h = hashlib.sha256()
        for x in (self.table, self.query, self.dual):
            h.update(np.ascontiguousarray(x))
        return h.digest()

    def save(self, path):
        np.savez(path, table=self.table, query=self.query, dual=self.dual)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))


def pattern(r):
    # Randomized orientation is common to all volumes and all bit counts.
    return np.random.default_rng(41169).choice([-1.0, 1.0], size=r)


def levels(x, bits):
    if bits not in (2, 4, 8) or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid level input")
    half = 1 << (bits - 1)
    scale = {2: 1.0, 4: 0.34, 8: 0.035}[bits] * np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    for _ in range(5):
        h = np.clip(np.floor(x / np.maximum(scale, 1.0e-20)), -half, half - 1) + 0.5
        scale = np.sum(h * x, axis=1, keepdims=True) / np.sum(h * h, axis=1, keepdims=True)
    scale = scale.astype("<f2")
    if not np.isfinite(scale).all():
        raise ValueError("Out of range")
    code = np.clip(np.floor(x / np.maximum(scale.astype(float), 1.0e-20)), -half, half - 1) + half
    return code.astype("u1"), scale[:, 0]


def pack_codes(x, bits):
    """Least significant code first within a byte."""
    if (
        x.dtype != np.uint8
        or bits not in (2, 4, 8)
        or x.size % (8 // bits)
        or x.max() >= (1 << bits)
    ):
        raise ValueError("Check fixed-width codes")
    group = 8 // bits
    parts = x.reshape(-1, group)
    out = np.zeros(len(parts), np.uint8)
    for k in range(group):
        out |= parts[:, k] << (bits * k)
    return out.tobytes()


def unpack_codes(raw, bits):
    if bits not in (2, 4, 8):
        raise ValueError("Check packed precision")
    a = np.frombuffer(raw, dtype=np.uint8)
    step = 8 // bits
    out = np.empty(len(a) * step, np.uint8)
    for k in range(step):
        out[k::step] = (a >> (k * bits)) & ((1 << bits) - 1)
    return out


def compress(x, bits):
    n, r = x.shape
    if bits not in BITS or r % 8 or not n or not np.isfinite(x).all():
        raise ValueError("Check vector packet")
    if r == 0 or bits == 16:
        a = x.astype("<f2")
        if not np.isfinite(a).all():
            raise ValueError("Coefficient exceeds binary16 range")
        return np.ones(n, dtype="<f2"), a.tobytes()
    code, scale = levels(dct(x * pattern(r), axis=1, norm="ortho"), bits)
    return scale, pack_codes(code, bits)


def expand(scale, raw, bits, r):
    n = len(scale)
    if r < 0 or r % 8 or bits not in BITS or n * r * bits != len(raw) * 8:
        raise ValueError("Check compression geometry")
    if r == 0 or bits == 16:
        return np.frombuffer(raw, dtype="<f2").reshape(n, r).astype(float)
    x = unpack_codes(raw, bits).reshape(n, r).astype(float) + 0.5 - (1 << (bits - 1))
    return idct(x * scale[:, None], axis=1, norm="ortho") * pattern(r)


@dataclass(frozen=True)
class Plan:
    n: int
    count: int
    data: bytes
    binding: bytes
    width: int

    @classmethod
    def make(cls, ids, ptr, vocab, binding, width, lexical):
        ptr = boundaries(ptr, len(ids))
        lens = np.diff(ptr)
        df = frequencies(ids, ptr, vocab)
        if lens.max() > 65535 or len(ids) > LIMIT or len(binding) != 32:
            raise ValueError("Source is outside the format limits")
        if lexical:
            blob = lens.astype("<u2").tobytes() + zlib.compress(ids.astype("<u2").tobytes(), 6)
        else:
            blob = zlib.compress(df.tobytes(), 6)
        return cls(len(lens), len(ids) if lexical else 0, blob, binding, width)

    def room(self, bits):
        if bits not in BITS:
            raise ValueError("Invalid bit depth")
        allowed = CAP - HEADER - len(self.data) - 6 * self.n
        if allowed < 0:
            raise ValueError("Even a lexical-only packet does not fit")
        return min(self.width, 8 * (allowed // (self.n * bits)))

    def write(self, mode, bits, coef, bias, lam):
        if (
            mode not in MODES
            or (mode == "none") != (self.count == 0)
            or coef.ndim != 2
            or coef.shape[0] != self.n
            or coef.shape[1] > self.room(bits)
            or bias.shape != (self.n,)
            or lam.shape != (self.n,)
            or (mode == "none" and np.any(lam))
        ):
            raise ValueError("Incompatible score and dictionary packet")
        gain, buf = compress(coef, bits)
        meta = np.stack((gain, bias, lam), axis=0).astype("<f2")
        if not np.isfinite(meta).all() or lam.min() < 0 or lam.max() > 2:
            raise ValueError("Check bias and lexical weights")
        prefix = PREFIX.pack(
            MAGIC,
            self.n,
            self.count,
            MODES.index(mode),
            bits,
            coef.shape[1],
            len(self.data),
            self.binding,
        )
        body = self.data + meta.tobytes() + buf
        blob = prefix + hashlib.sha256(prefix + body).digest() + body
        if len(blob) > CAP:
            raise ArithmeticError("Record exceeds the price")
        return blob


def inflate(blob, n):
    if not 0 < n <= LIMIT:
        raise ValueError("Invalid number of codes")
    dec = zlib.decompressobj()
    try:
        raw = dec.decompress(blob, max_length=n * 2 + 1)
    except zlib.error as exc:
        raise ValueError("Invalid packed tokens") from exc
    if len(raw) != n * 2 or not dec.eof or dec.unused_data or dec.unconsumed_tail:
        raise ValueError("Check decompressed token size")
    return np.frombuffer(raw, dtype="<u2")


@dataclass(frozen=True)
class Packet:
    mode: str
    bits: int
    df: np.ndarray
    ids: np.ndarray | None
    ptr: np.ndarray | None
    coef: np.ndarray
    bias: np.ndarray
    lam: np.ndarray
    binding: bytes

    @classmethod
    def read(cls, blob, shared, binding=None):
        if not HEADER <= len(blob) <= CAP:
            raise ValueError("Check length")
        binding = shared.digest() if binding is None else binding
        prefix, checksum, body = blob[: PREFIX.size], blob[PREFIX.size : HEADER], blob[HEADER:]
        if hashlib.sha256(prefix + body).digest() != checksum:
            raise ValueError("Checksum mismatch")
        magic, n, count, kind, bits, r, size, digest = PREFIX.unpack(prefix)
        if (
            magic != MAGIC
            or digest != binding
            or not 0 < n <= 65535
            or kind >= len(MODES)
            or not 0 <= count <= LIMIT
            or bits not in BITS
            or r > shared.width
            or r % 8
            or size + 6 * n + (n * r * bits) // 8 != len(body)
            or (kind != 0) != bool(count)
        ):
            raise ValueError("Invalid record header")
        if count:
            if size <= 2 * n:
                raise ValueError("Need offsets and token stream")
            ptr = np.r_[0, np.frombuffer(body[: 2 * n], dtype="<u2").cumsum(dtype=np.int64)]
            ids = inflate(body[2 * n : size], count)
            df = frequencies(ids, ptr, len(shared.table))
        else:
            ptr = ids = None
            df = inflate(body[:size], len(shared.table))
            if df.max() > n:
                raise ValueError("Document frequencies exceed source")
        scale, bias, lam = (
            np.frombuffer(body[size : size + 6 * n], dtype="<f2").reshape(3, n).astype(float)
        )
        coef = expand(scale, body[size + 6 * n :], bits, r)
        if (
            not all(np.isfinite(a).all() for a in (coef, bias, lam, scale))
            or lam.min() < 0
            or lam.max() > 2
            or scale.min() < 0
            or (not count and lam.any())
        ):
            raise ValueError("Corrupt coefficients")
        return cls(MODES[kind], bits, df, ids, ptr, coef, bias, lam, digest)

    def idf(self, ids):
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(self.df)
        ):
            raise ValueError("Invalid query codes")
        return 1.0 + np.log((len(self.coef) + 1.0) / (1.0 + self.df[ids].astype(float)))


def average(a, ptr, w):
    if a.ndim != 2 or len(a) != len(w) or w.ndim != 1 or not np.isfinite(w).all() or w.min() <= 0:
        raise ValueError("Invalid query mass")
    ptr = boundaries(ptr, len(a))
    return np.add.reduceat(a * w[:, None], ptr[:-1], axis=0) / np.add.reduceat(w, ptr[:-1])[:, None]


def lexical(query, table, inv, ptr, mode):
    """Score only the distinct vocabulary, then distribute results to their occurrences."""
    sim = query @ table.T
    t = np.sqrt(query.shape[1]) / 2.0
    if mode == "tilt":
        np.exp(t * sim, out=sim)
    tile = sim[:, inv].T
    if mode == "max":
        return np.maximum.reduceat(tile, ptr[:-1], axis=0).T
    a = np.add.reduceat(tile, ptr[:-1], axis=0).T / np.diff(ptr)
    if mode == "tilt":
        a = np.log(a) / t
    elif mode != "mean":
        raise ValueError("Unknown dictionary response")
    return a


class Reader:
    def __init__(self, shared, packet):
        if shared.digest() != packet.binding:
            raise ValueError("Wrong dictionary")
        self.packet = packet
        self.query = shared.query[:, : packet.coef.shape[1]].astype(float)
        if packet.ids is not None:
            code, self.inv = np.unique(packet.ids, return_inverse=True)
            self.table = shared.table[code].astype(float)

    def score(self, directions, ids, ptr, block=16):
        p = self.packet
        if block < 1 or len(directions) != len(ids):
            raise ValueError("Invalid query shape")
        u = unit(directions)
        w = p.idf(ids)
        q = average(u, ptr, w)
        out = (q @ self.query) @ p.coef.T + p.bias
        if p.mode != "none":
            rows = np.repeat(np.arange(len(out)), np.diff(ptr))
            weights = w / np.add.reduceat(w, ptr[:-1])[rows]
            batch = np.zeros_like(out)
            for i in range(0, len(u), block):
                sl = slice(i, i + block)
                scores = lexical(u[sl], self.table, self.inv, p.ptr, p.mode)
                np.add.at(batch, rows[sl], scores * weights[sl, None])
            out += p.lam * batch
        return out

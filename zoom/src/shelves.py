"""A three-byte-per-position envelope for an ordered sequence of bounded passage packets."""

import hashlib
import struct
from dataclasses import dataclass

import numpy as np

from .bearings import boundaries
from .compass import BITS, CAP, HEADER, Packet, Plan

RATE = 3
BLOCK = 384
SPAN = 72000
SEAL = struct.Struct("<8sIHH32s")
LENGTH = struct.Struct("<I")
MAGIC = b"VZSHELF1"


def blocks(ptr, span=SPAN, limit=BLOCK):
    if (
        ptr.ndim != 1
        or len(ptr) < 2
        or span < 1
        or limit < 1
        or len(ptr) > 65536
        or np.diff(ptr.astype(np.int64)).max() > span
    ):
        raise ValueError("Check passage sizes")
    p = boundaries(ptr, int(ptr[-1]))
    a = 0
    while a < len(p) - 1:
        b = min(a + limit, int(np.searchsorted(p, p[a] + span, side="right")) - 1)
        if b <= a:
            raise ValueError("No complete passage fits")
        yield slice(a, b), slice(p[a], p[b]), p[a : b + 1] - p[a]
        a = b


@dataclass(frozen=True)
class Envelope:
    count: int
    passages: int
    segments: tuple

    @classmethod
    def make(cls, shared, ids, ptr, span=SPAN, limit=BLOCK):
        ptr = boundaries(ptr, len(ids))
        binding = shared.digest()
        pieces = []
        for index, sl, p in blocks(ptr, span, limit):
            layout = Plan.make(ids[sl], p, len(shared.table), binding, shared.width, True)
            pieces.append((index, sl, p, layout))
        return cls(len(ids), len(ptr) - 1, tuple(pieces))

    @property
    def fixed(self):
        return SEAL.size + sum(
            LENGTH.size + HEADER + len(p.data) + 6 * p.n for _, _, _, p in self.segments
        )

    @property
    def allowance(self):
        return RATE * self.count

    @property
    def widths(self):
        if self.fixed >= self.allowance:
            raise ValueError("The token record exceeds the rate")
        extra = self.allowance - self.fixed
        out = {}
        for bits in BITS:
            global_width = 8 * (extra // (self.passages * bits))
            bound = 280 if bits == 16 else 384
            out[bits] = min(global_width, bound, *(p.room(bits) for _, _, _, p in self.segments))
        if min(out.values()) <= 0:
            raise ValueError("Infeasible combination of rate, shape and precision")
        return out

    def write(self, blobs):
        if len(blobs) != len(self.segments):
            raise ValueError("Packet count mismatch")
        body = bytearray()
        for blob in blobs:
            if not HEADER <= len(blob) <= CAP:
                raise ValueError("Packet size outside allowed range")
            body += LENGTH.pack(len(blob))
            body += blob
        if SEAL.size + len(body) > self.allowance:
            raise ValueError("Whole-volume allowance exceeded")
        check = hashlib.sha256(body).digest()
        return SEAL.pack(MAGIC, self.count, self.passages, len(blobs), check) + bytes(body)


def merge(packets):
    if not packets:
        raise ValueError("Empty packet group")
    first = packets[0]
    state = (first.mode, first.bits, first.coef.shape[1], first.binding)
    if first.mode == "none" or any(
        p.ids is None or p.ptr is None or (p.mode, p.bits, p.coef.shape[1], p.binding) != state
        for p in packets
    ):
        raise ValueError("Inconsistent packet group")
    lengths = np.concatenate([np.diff(p.ptr) for p in packets])
    if len(lengths) > 65535:
        raise ValueError("Too many passages")
    ptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    df = np.sum([p.df for p in packets], axis=0, dtype=np.int64)
    if df.max() > len(lengths):
        raise ValueError("Excess document frequency")
    return Packet(
        first.mode,
        first.bits,
        df.astype("<u2"),
        np.concatenate([p.ids for p in packets]),
        ptr,
        np.vstack([p.coef for p in packets]),
        np.concatenate([p.bias for p in packets]),
        np.concatenate([p.lam for p in packets]),
        first.binding,
    )


def read(blob, shared):
    if len(blob) < SEAL.size:
        raise ValueError("Missing header")
    magic, n, m, count, check = SEAL.unpack_from(blob)
    if (
        magic != MAGIC
        or not 1 <= count <= m
        or m > n
        or len(blob) > RATE * n
        or hashlib.sha256(blob[SEAL.size :]).digest() != check
    ):
        raise ValueError("Bad header, checksum or rate")
    k = SEAL.size
    packets = []
    binding = shared.digest()
    for _ in range(count):
        if k + LENGTH.size > len(blob):
            raise ValueError("Missing packet size")
        size = LENGTH.unpack_from(blob, k)[0]
        k += LENGTH.size
        if not HEADER <= size <= CAP or k + size > len(blob):
            raise ValueError("Invalid packet size")
        p = Packet.read(blob[k : k + size], shared, binding)
        if p.ids is None or len(p.ids) > SPAN or len(p.coef) > BLOCK:
            raise ValueError("Packet contents exceed permitted shape")
        packets.append(p)
        k += size
    if k != len(blob):
        raise ValueError("Trailing record bytes")
    ans = merge(packets)
    if n != len(ans.ids) or m != len(ans.ptr) - 1:
        raise ValueError("Incorrect source length")
    return ans

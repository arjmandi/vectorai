"""A jointly orthogonalized global and local coefficient field, including support charges."""

import struct
import zlib

import numpy as np
import spectral as law
from record import quantize, unpack

MAGIC = b"VEX1"
HEADER = struct.Struct("<4sBBBBIIIIII")
BITS = 4
PER = 2 + 3 * BITS
INDEX = PER + 2
D = law.D


def compress(labels):
    if np.min(labels) < 0 or np.max(labels) > 255:
        raise ValueError("Invalid group index")
    if np.any(labels):
        return zlib.compress(labels.astype(np.uint8).tobytes(), 9)
    return b""


def decompress(blob, n):
    if not blob:
        return np.zeros(n, int)
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob, n + 1)
    if len(raw) != n or decoder.unused_data or decoder.unconsumed_tail or not decoder.eof:
        raise ValueError("Wrong length in support map")
    return np.frombuffer(raw, np.uint8).astype(int)


class Basis:
    def __init__(self, ids, groups):
        self.n = len(groups)
        self.r = len(ids)
        self.ids = np.asarray(ids, dtype=int)
        self.labels = np.asarray(groups, dtype=int)
        self.k = int(self.labels.max())
        if (
            self.n % law.M
            or not 1 <= self.n <= 65535
            or not 0 < self.r <= self.n
            or self.r + self.k > self.n
            or self.ids[0] < 0
            or self.ids[-1] >= self.n
            or np.any(np.diff(self.ids) <= 0)
            or self.k > 255
            or self.labels.min() < 0
        ):
            raise ValueError("Invalid coefficient layout")
        self.min_eigen = 1.0
        self.local = None
        if self.k:
            counts = np.bincount(self.labels, minlength=self.k + 1)[1:]
            if not np.all(counts):
                raise ValueError("Missing support")
            if self.k * self.n > 8_000_000:
                raise ValueError("Oversized local basis")
            locations = np.eye(self.k + 1)[self.labels, 1:] / np.sqrt(counts)
            angular = law.transform(locations)[self.ids]
            gram = np.eye(self.k) - angular.T @ angular
            self.min_eigen = float(np.linalg.eigvalsh(gram)[0])
            if self.min_eigen < 1e-5:
                raise ValueError("Degenerate basis")
            r = np.linalg.cholesky(gram).T
            projected = locations - law.expand(angular, self.ids, self.n)
            self.local = np.linalg.solve(r.T, projected.T).T

    def analyze(self, y):
        out = law.transform(y)[self.ids]
        if self.k:
            out = np.vstack((out, self.local.T @ y))
        return out

    def expand(self, theta):
        c = law.expand(theta[: self.r], self.ids, self.n)
        if self.k:
            c += self.local @ theta[self.r :]
        return c

    def project(self, y):
        return self.expand(self.analyze(y))

    def fit(self, y, family, steps=9):
        target = self.analyze(y)
        theta = target / law.A
        if family != "linear":
            for _ in range(steps):
                state = law.endpoint(self.expand(theta), family)
                theta += (target - self.analyze(state)) / law.A
        return theta


def mode_count(cap, labels):
    return min(
        len(labels) - int(labels.max()),
        (cap - HEADER.size - len(compress(labels)) - PER * int(labels.max())) // INDEX,
    )


def encode(basis, theta, family, cap, use):
    if theta.shape != (basis.r + basis.k, D) or not np.isfinite(theta).all() or not 0 <= use < 10:
        raise ValueError("Invalid coefficient matrix")
    blob = compress(basis.labels)
    payload, _ = quantize(theta, BITS)
    body = basis.ids.astype("<u2").tobytes() + blob + payload
    fields = (
        MAGIC,
        1,
        law.FAMILIES.index(family),
        BITS,
        use,
        basis.n,
        basis.r,
        basis.k,
        len(blob),
        len(body),
    )
    head = HEADER.pack(*fields, 0)[:-4]
    check = zlib.crc32(body, zlib.crc32(head))
    data = head + struct.pack("<I", check) + body
    if len(data) > cap:
        raise ValueError("Record exceeds cap")
    return data.ljust(cap, b"\0")


def read(data):
    magic, v, f, bits, use, n, r, k, meta, length, crc = HEADER.unpack_from(data)
    end = HEADER.size + length
    body = data[HEADER.size : end]
    if (
        magic != MAGIC
        or v != 1
        or f >= len(law.FAMILIES)
        or bits != BITS
        or use >= 10
        or not 0 < n <= 65535
        or n % law.M
        or not 0 < r <= n
        or k > 255
        or r + k > n
        or bool(k) != bool(meta)
        or length != INDEX * r + PER * k + meta
        or end > len(data)
        or any(data[end:])
        or crc != zlib.crc32(body, zlib.crc32(data[: HEADER.size - 4]))
    ):
        raise ValueError("Invalid record")
    ids = np.frombuffer(body[: 2 * r], dtype="<u2").astype(int)
    labels = decompress(body[2 * r : 2 * r + meta], n)
    if int(labels.max()) != k:
        raise ValueError("Unused support")
    basis = Basis(ids, labels)
    payload = body[2 * r + meta :]
    scales = np.frombuffer(payload[: 2 * (r + k)], dtype="<f2").astype(float)
    q = unpack(payload[2 * (r + k) :], (r + k) * D, BITS).astype(int).reshape(-1, D) - 7
    if np.any(q > 7) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid quantized coefficient")
    return basis, scales[:, None] * q, law.FAMILIES[f]


def solve(wire, q=None, *, reference=False, disable=False):
    if q is not None:
        raise ValueError("No external states")
    basis, coef, family = read(wire)
    return law.endpoint(basis.expand(coef), family, reference, disable)[None]

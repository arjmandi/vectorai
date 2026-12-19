"""Order-aware membership streams and a common factor basis for all three readers."""

import struct
import zlib

import numpy as np
import spectral as law
from record import quantize, unpack

MAGIC = b"VFC1"
HEADER = struct.Struct("<4sBBBBIIIIII")
SHAPE = struct.Struct("<BH")
LIMIT = 96
FACTORS = 7
MAX_CLASSES = 12


def canonical(a):
    """Relabel a partition by order of first appearance, irrespective of label values."""
    _, first, ids = np.unique(a, axis=0, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[ids.reshape(-1)]


def digits(k, n):
    return ((k**n - 1).bit_length() + 7) // 8


def period(column):
    # Prefix function of Knuth, Morris and Pratt. Allow a final partial repeat.
    failure = np.zeros(len(column), int)
    for i in range(1, len(column)):
        j = failure[i - 1]
        while j and column[i] != column[j]:
            j = failure[j - 1]
        failure[i] = j + (column[i] == column[j])
    return len(column) - int(failure[-1])


def labels_to_bytes(labels):
    if (
        labels.ndim != 2
        or not 1 <= len(labels) <= 65535 // law.M
        or labels.shape[1] > FACTORS
        or labels.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid dimensions or class dtype")
    output = bytearray()
    for col in labels.T:
        k = int(col.max()) + 1
        if not (2 <= k <= MAX_CLASSES and np.array_equal(canonical(col), col)):
            raise ValueError("Noncanonical membership")
        length = period(col)
        value = 0
        for symbol in col[:length][::-1]:
            value = value * k + int(symbol)
        output.extend(SHAPE.pack(k, length))
        output.extend(value.to_bytes(digits(k, length), "little"))
    return bytes(output)


def bytes_to_labels(blob, s, count):
    if not (0 <= count <= FACTORS and 1 <= s <= 65535 // law.M):
        raise ValueError("Invalid group count")
    result = np.empty((s, count), int)
    offset = 0
    for col in result.T:
        if offset + SHAPE.size > len(blob):
            raise ValueError("Incomplete partition")
        k, length = SHAPE.unpack_from(blob, offset)
        offset += SHAPE.size
        if not 2 <= k <= MAX_CLASSES or not k <= length <= s:
            raise ValueError("Invalid alphabet or period")
        end = offset + digits(k, length)
        value = int.from_bytes(blob[offset:end], "little")
        for i in range(length):
            value, col[i] = divmod(value, k)
        if value:
            raise ValueError("Unused sequence code")
        col[length:] = col[np.arange(length, s) % length]
        offset = end
    if offset != len(blob) or labels_to_bytes(result) != blob:
        raise ValueError("Noncanonical factor stream")
    return result


def contrasts(labels):
    """Return a reproducible orthonormal basis for class effects and pair interactions."""
    s = len(labels)
    u = np.empty((s, min(LIMIT, s)), float, order="F")
    rank = 0

    def append(v):
        nonlocal rank
        if rank == u.shape[1]:
            return
        block = u[:, :rank]
        for _ in range(2):
            v = v - block @ (block.T @ v)
        size = np.linalg.norm(v)
        if size > 1e-8:
            u[:, rank] = v / size
            rank += 1

    append(np.ones(s))
    blocks = []
    for col in labels.T:
        effects = []
        for i in range(1, int(col.max()) + 1):
            # Helmert contrasts, followed by empirical centering and orthogonalization.
            x = np.where(col < i, 1.0, np.where(col == i, -float(i), 0.0))
            append(x)
            effects.append(x)
        blocks.append(effects)
    for j in range(len(blocks)):
        for i in range(j):
            for a in blocks[i]:
                for b in blocks[j]:
                    append(a * b)
                    if rank == u.shape[1]:
                        return u
    return u[:, :rank]


class Grid:
    def __init__(self, labels):
        self.blob = labels_to_bytes(labels)
        self.labels = labels
        self.n = len(labels) * law.M
        self.matrix = contrasts(labels)
        self.count = self.matrix.shape[1] * law.M

    def analyze(self, y):
        return (self.matrix.T @ y.reshape(len(self.labels), -1)).reshape(self.count, -1)

    def capacity(self, cap, bits):
        return min(self.count, (cap - HEADER.size - len(self.blob)) // (4 + 3 * bits))

    def expand(self, ids, theta):
        z = np.zeros((self.count, theta.shape[1]))
        z[ids] = theta
        return (self.matrix @ z.reshape(self.matrix.shape[1], -1)).reshape(self.n, -1)

    def fit(self, y, ids, family, steps=9):
        target = self.analyze(y)[ids]
        theta = target / law.A
        if family != "linear":
            for _ in range(steps):
                state = law.endpoint(self.expand(ids, theta), family)
                theta += (target - self.analyze(state)[ids]) / law.A
        return theta


def valid(ids, grid):
    return (
        ids.ndim == 1
        and ids.dtype.kind in "iu"
        and 0 < len(ids) <= grid.count
        and ids[0] >= 0
        and ids[-1] < grid.count
        and np.all(ids[1:] > ids[:-1])
    )


def encode(grid, ids, theta, family, bits, cap, use):
    if (
        not 0 <= use < 10
        or not 2 <= bits <= 8
        or not valid(ids, grid)
        or len(ids) > grid.capacity(cap, bits)
        or theta.shape != (len(ids), law.D)
        or not np.isfinite(theta).all()
    ):
        raise ValueError("Invalid factor record")
    payload, _ = quantize(theta, bits)
    body = grid.blob + ids.astype("<u2").tobytes() + payload
    fields = (
        MAGIC,
        1,
        law.FAMILIES.index(family),
        bits,
        use,
        grid.n,
        len(ids),
        grid.labels.shape[1],
        len(grid.blob),
        len(body),
    )
    header = HEADER.pack(*fields, 0)[:-4]
    check = zlib.crc32(body, zlib.crc32(header))
    record = header + struct.pack("<I", check) + body
    if len(record) > cap:
        raise ValueError("Factor record exceeds byte ceiling")
    return record.ljust(cap, b"\0")


def read(data):
    if len(data) < HEADER.size:
        raise ValueError("Incomplete factor record")
    magic, version, f, bits, use, n, r, k, meta, length, crc = HEADER.unpack_from(data)
    end = HEADER.size + length
    body = data[HEADER.size : end]
    if (
        magic != MAGIC
        or version != 1
        or f >= len(law.FAMILIES)
        or not 2 <= bits <= 8
        or use >= 10
        or not 0 < n <= 65535
        or n % law.M
        or not 0 < r <= n
        or length != (4 + 3 * bits) * r + meta
        or end > len(data)
        or any(data[end:])
        or crc != zlib.crc32(body, zlib.crc32(data[: HEADER.size - 4]))
    ):
        raise ValueError("Invalid factor record")
    grid = Grid(bytes_to_labels(body[:meta], n // law.M, k))
    ids = np.frombuffer(body[meta : meta + 2 * r], dtype="<u2").astype(int)
    if not valid(ids, grid):
        raise ValueError("Invalid spatial modes")
    scales = np.frombuffer(body[meta + 2 * r : meta + 4 * r], dtype="<f2").astype(float)
    limit = (1 << (bits - 1)) - 1
    q = unpack(body[meta + 4 * r :], r * law.D, bits).astype(int).reshape(-1, law.D) - limit
    if np.any(q > limit) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid quantized coefficient")
    return grid, ids, scales[:, None] * q, law.FAMILIES[f]


def solve(wire, prior=None, *, reference=False, disable=False):
    if prior is not None:
        raise ValueError("External table forbidden")
    grid, ids, theta, family = read(wire)
    return law.endpoint(grid.expand(ids, theta), family, reference, disable)

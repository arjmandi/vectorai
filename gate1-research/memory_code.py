"""Causal probability model and rANS stream over quantized semantic features."""

import struct

import numpy as np

HEADER = struct.Struct("<4sBBBB6I")
MAGIC = b"VRM1"
BITS = 15
SCALE = 1 << BITS
LOW = 1 << 23
EXP = np.rint(1e8 * np.exp(np.arange(-8192, 1) / 512)).astype(np.int64)


# A single cell is (action, subject, room, item, recipient as person).
class History:
    def __init__(self):
        self.rooms = np.full(8, -1, int)
        self.seen = np.full(8, -1000, int)
        self.holders = np.full(4, -1, int)
        self.objects = np.full(4, -1000, int)
        self.last = -1
        self.actor = -1
        self.role = -1
        self.t = 0

    def update(self, cell):
        v, p, r, o, b = cell
        if p >= 0:
            self.seen[p] = self.t
        if v == 0:
            self.rooms[p] = r
        if v == 1:
            self.rooms[p] = -1
        if o >= 0:
            self.holders[o] = p if v == 2 else (b if v == 4 else -1)
            self.objects[o] = self.t
        self.last, self.actor, self.role = v, p, b
        self.t += 1

    def features(self, cells):
        v, p, r, o, b = cells.T
        same = (r >= 0) & (self.rooms[p] == r)
        holder = self.holders[o]
        occupied = (holder >= 0) & (o >= 0)
        nearby = (self.rooms[p] >= 0) & (self.rooms[p] == self.rooms[b])
        recent = self.t - self.seen[p]
        age = self.t - self.objects[o]
        values = [
            np.ones(len(p), bool),
            same,
            self.rooms[p] < 0,
            occupied,
            (holder == b) & occupied,
            (holder == p) & occupied,
            nearby,
            (self.rooms[b] < 0),
            self.actor == p,
            self.role == p,
            self.actor == b,
            self.role == b,
            age == 1,
            age <= 4,
            age <= 16,
            recent == 1,
            recent <= 4,
            recent <= 16,
        ]
        values.extend(np.full(len(p), k == self.last) for k in range(5))
        values.extend(np.full(len(p), self.t % 2 == 0) for _ in range(1))
        return np.stack(values, axis=1).astype(np.int16)


def probabilities(history, cells, coef):
    feat = history.features(cells)
    score = np.sum(feat * coef[cells[:, 0]].astype(np.int32), axis=1)
    weights = EXP[np.maximum(score - score.max(), -8192) + 8192]
    mass = weights * (SCALE - len(cells))
    total = weights.sum()
    # Deterministic cumulative integer apportionment, each cell gets at least one.
    return np.r_[0, np.cumsum(mass) // total + np.arange(1, len(cells) + 1)]


def compress(ids, cells, coef):
    history = History()
    stack = []
    for i in ids:
        cdf = probabilities(history, cells, coef)
        stack.append((int(cdf[i]), int(cdf[i + 1] - cdf[i])))
        history.update(cells[i])
    value = LOW
    blob = bytearray()
    for start, freq in reversed(stack):
        while value >= ((LOW >> BITS) << 8) * freq:
            blob.append(value & 255)
            value >>= 8
        value = ((value // freq) << BITS) + value % freq + start
    return struct.pack("<I", value) + bytes(blob[::-1])


def decompress(blob, n, cells, coef):
    if len(blob) < 4:
        raise ValueError("incomplete rANS state")
    (value,) = struct.unpack_from("<I", blob)
    history = History()
    out = []
    j = 4
    for _ in range(n):
        cdf = probabilities(history, cells, coef)
        rem = value & (SCALE - 1)
        i = int(np.searchsorted(cdf, rem, side="right")) - 1
        start = int(cdf[i])
        value = (value >> BITS) * (int(cdf[i + 1]) - start) + rem - start
        while value < LOW:
            if j >= len(blob):
                raise ValueError("short rANS stream")
            value = (value << 8) + blob[j]
            j += 1
        out.append(i)
        history.update(cells[i])
    if value != LOW or j != len(blob):
        raise ValueError("noncanonical ending")
    return np.array(out)

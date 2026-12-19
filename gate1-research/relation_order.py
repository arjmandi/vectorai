"""Adaptive order coding of the paid projection regions. Only causal prefixes are used."""

import struct

import numpy as np
from qa_rate import SCALE, L
from qa_wire import SIZE
from turn_range import CONCENTRATIONS, decode, encode

# Options specify shared-neighbor mass, local transition mass and number of preceding regions.
# A value of zero for shared mass omits the public transition model.
MODELS = ((0, 4, 1), (0, 4, 3), (64, 4, 1), (64, 4, 3), (256, 4, 3), (256, 16, 3), (1024, 4, 3))
EXTRA = tuple(10000 + i for i in range(len(MODELS)))
TAGS = CONCENTRATIONS + EXTRA
INDEX = np.arange(SIZE + 1, dtype="i8")


class Prediction:
    def __init__(self, p, tag):
        self.shared, self.mass, self.depth = MODELS[EXTRA.index(tag)]
        self.order = p["order"]
        self.prior = 128 * np.r_[0, np.cumsum(p["count"], dtype="i8")]
        self.seen = {}
        self.prefix = ()
        self.previous = None

    def cdf(self):
        base = (self.prior * SCALE) // self.prior[-1]
        if self.previous is not None and self.shared:
            f = self.order[self.previous]
            base = (self.shared * base + SCALE * f) // (int(f[-1]) + self.shared)
        for width in range(1, len(self.prefix) + 1):
            c = self.seen.get(self.prefix[-width:])
            if c is not None:
                base = (self.mass * base + SCALE * c) // (int(c[-1]) + self.mass)
        return INDEX + ((SCALE - SIZE) * base) // SCALE

    def update(self, a):
        self.prior[a + 1 :] += SCALE
        for width in range(1, len(self.prefix) + 1):
            key = self.prefix[-width:]
            if key not in self.seen:
                self.seen[key] = np.zeros(SIZE + 1, dtype="i8")
            self.seen[key][a + 1 :] += 1
        self.prefix = (*self.prefix, a)[-self.depth :]
        self.previous = a


def compress(g, p, tag):
    if tag in CONCENTRATIONS:
        return encode(g, p["count"], tag)
    if not 1 <= len(g) <= 2048 or np.any((g < 0) | (g >= SIZE)):
        raise ValueError("Invalid sequence")
    prior = Prediction(p, tag)
    sequence = []
    for a in map(int, g):
        t = prior.cdf()
        sequence.append((int(t[a]), int(t[a + 1] - t[a])))
        prior.update(a)
    out = bytearray()
    state = L
    for start, f in reversed(sequence):
        while state >= ((L // SCALE) << 8) * f:
            out.append(state & 255)
            state >>= 8
        state = (state // f) * SCALE + state % f + start
    return struct.pack("<I", state) + bytes(out[::-1])


def expand(blob, n, p, tag):
    if tag in CONCENTRATIONS:
        return decode(blob, n, p["count"], tag)
    if not 1 <= n <= 2048 or len(blob) < 4 or tag not in EXTRA:
        raise ValueError("Invalid ordered data")
    state = struct.unpack_from("<I", blob)[0]
    if not L <= state < (L << 8):
        raise ValueError("Bad range state")
    prior = Prediction(p, tag)
    out = np.empty(n, int)
    pos = 4
    for i in range(n):
        low = state % SCALE
        t = prior.cdf()
        a = int(np.searchsorted(t, low, side="right")) - 1
        out[i] = a
        f = int(t[a + 1] - t[a])
        state = f * (state // SCALE) + low - int(t[a])
        while state < L:
            if pos >= len(blob):
                raise ValueError("Truncated data")
            state = (state << 8) + blob[pos]
            pos += 1
        prior.update(a)
    if pos != len(blob) or state != L:
        raise ValueError("Noncanonical end of stream")
    return out


def shortest(g, p, tags=TAGS):
    return min(((m, compress(g, p, m)) for m in tags), key=lambda t: len(t[1]))

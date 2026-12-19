"""Adaptive region frequencies. The class and every byte are part of the record."""

import struct

import numpy as np
from qa_rate import SCALE, L, decode_regions, encode_regions
from qa_wire import REGION_BITS, SIZE

# -1 packs all ten bits, zero uses the original frequencies.
CONCENTRATIONS = (-1, 0, 32, 128, 512, 2048)


def init(count, mass):
    if count.shape != (SIZE,) or not np.all(count > 0) or count.sum() != SCALE or mass <= 0:
        raise ValueError("Invalid public region prior")
    return mass * np.r_[0, np.cumsum(count, dtype="i8")]


def cdf(k, cum, z):
    return k + (SCALE - SIZE) * cum // z


def encode(g, count, mass):
    if mass not in CONCENTRATIONS or not len(g) or ((g < 0) | (g >= SIZE)).any():
        raise ValueError("Invalid region data")
    if mass == -1:
        bits = (g[:, None] >> np.arange(REGION_BITS)) & 1
        return np.packbits(bits.astype("u1"), bitorder="little").tobytes()
    if not mass:
        return encode_regions(g, count)
    freq = init(count, mass)
    freq += np.r_[0, np.cumsum(np.bincount(g, minlength=SIZE))] * SCALE
    state = L
    out = bytearray()
    for i in range(len(g) - 1, -1, -1):
        a = int(g[i])
        freq[a + 1 :] -= SCALE
        total = (i + mass) * SCALE
        start = cdf(a, int(freq[a]), total)
        f = cdf(a + 1, int(freq[a + 1]), total) - start
        while state >= ((L // SCALE) << 8) * f:
            out.append(state & 255)
            state >>= 8
        state = (state // f) * SCALE + state % f + start
    return struct.pack("<I", state) + bytes(out[::-1])


def decode(blob, n, count, mass):
    if mass not in CONCENTRATIONS or not 1 <= n <= 2048:
        raise ValueError("Bad region length or concentration")
    if mass == -1:
        x = np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little")
        used = n * REGION_BITS
        if len(blob) != (used + 7) // 8 or x[used:].any():
            raise ValueError("Invalid raw group bytes")
        return x[:used].reshape(n, -1) @ (1 << np.arange(REGION_BITS))
    if not mass:
        return decode_regions(blob, n, count)
    if len(blob) < 4:
        raise ValueError("Missing range state")
    state = struct.unpack_from("<I", blob)[0]
    if not L <= state < (L << 8):
        raise ValueError("Invalid range state")
    idx = np.arange(SIZE + 1)
    freq = init(count, mass)
    out = np.empty(n, int)
    pos = 4
    for i in range(n):
        low = state % SCALE
        tab = cdf(idx, freq, (i + mass) * SCALE)
        a = int(np.searchsorted(tab, low, side="right")) - 1
        out[i] = a
        f = int(tab[a + 1] - tab[a])
        state = f * (state // SCALE) + low - int(tab[a])
        while state < L:
            if pos >= len(blob):
                raise ValueError("Short region packet")
            state = (state << 8) + blob[pos]
            pos += 1
        freq[a + 1 :] += SCALE
    if state != L or pos != len(blob):
        raise ValueError("Region packet is not canonical")
    return out


def shortest(g, count):
    choices = [(mass, encode(g, count, mass)) for mass in CONCENTRATIONS]
    return min(choices, key=lambda t: len(t[1]))

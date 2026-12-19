"""Static variable-length encoding of projected or full contextual vectors."""

import struct
import zlib

import numpy as np
from word_prefix import HEADER, LENGTHS, words

MAGIC = b"VFP1"


def encode(code, d, cap):
    if d not in (64, 384) or np.any((code < 0) | (code >= len(LENGTHS))):
        raise ValueError("Invalid source code")
    w = words()
    bits = "".join(w[int(i)] for i in code)
    body = np.packbits(np.frombuffer(bits.encode(), np.uint8) - 48).tobytes()
    prefix = HEADER.pack(MAGIC, 1, 0, d, len(code), len(w), len(bits), 0, len(body), 0)[:-4]
    data = prefix + struct.pack("<I", zlib.crc32(body, zlib.crc32(prefix))) + body
    if len(data) > cap:
        raise ValueError("Outside rate")
    return data.ljust(cap, b"\0")


def decode(wire, table):
    magic, version, pad, d, n, k, bits, zero, length, crc = HEADER.unpack_from(wire)
    last = HEADER.size + length
    body = wire[HEADER.size : last]
    if (
        magic != MAGIC
        or version != 1
        or pad
        or d not in (64, 384)
        or k != len(LENGTHS)
        or zero
        or last > len(wire)
        or any(wire[last:])
        or table.shape != (k, d)
        or (bits + 7) // 8 != length
        or zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Invalid static record")
    alphabet = {w: i for i, w in enumerate(words())}
    stream = np.unpackbits(np.frombuffer(body, np.uint8))
    if stream[bits:].any():
        raise ValueError("Invalid trailing bits")
    key = ""
    symbols = []
    for bit in stream[:bits]:
        key += "1" if bit else "0"
        if key in alphabet:
            symbols.append(alphabet[key])
            key = ""
    if key or len(symbols) != n:
        raise ValueError("Wrong number of states")
    return table[symbols].astype(float)

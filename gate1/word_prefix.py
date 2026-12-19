"""A fixed prefix code for static state quantization. No token vocabulary."""

import struct
import zlib

import numpy as np

LENGTHS = np.array([1] + [4] * 3 + [5] * 2 + [6] * 6 + [7] * 20)
HEADER = struct.Struct("<4sBBHIIIIII")
MAGIC = b"VPX1"


def words():
    codes = []
    code, last = 0, 0
    for length in LENGTHS:
        code <<= int(length) - last
        codes.append(format(code, f"0{length}b"))
        code += 1
        last = int(length)
    assert code == 2**last
    return codes


def encode(ids, cap):
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or np.any((ids < 0) | (ids >= len(LENGTHS))):
        raise ValueError("Invalid source symbols")
    dictionary = words()
    bits = "".join(dictionary[i] for i in ids)
    stream = np.packbits(np.frombuffer(bits.encode(), np.uint8) - 48).tobytes()
    prefix = HEADER.pack(MAGIC, 1, 0, 24, len(ids), len(LENGTHS), len(bits), 0, len(stream), 0)[:-4]
    checksum = zlib.crc32(stream, zlib.crc32(prefix))
    data = prefix + struct.pack("<I", checksum) + stream
    if len(data) > cap:
        raise ValueError("Cap too small")
    return data.ljust(cap, b"\0")


def solve(wire, table):
    magic, version, opt, d, n, k, bits, pad, size, crc = HEADER.unpack_from(wire)
    end = HEADER.size + size
    body = wire[HEADER.size : end]
    if (
        magic != MAGIC
        or version != 1
        or opt
        or d != 24
        or k != len(LENGTHS)
        or pad
        or any(wire[end:])
        or len(body) != size
        or size != (bits + 7) // 8
        or zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4])) != crc
        or table.shape != (k, d)
    ):
        raise ValueError("Invalid static codes")
    decode = {seq: i for i, seq in enumerate(words())}
    stream = np.unpackbits(np.frombuffer(body, np.uint8))
    if np.any(stream[bits:]):
        raise ValueError("Nonzero fill bits")
    symbols = []
    acc = ""
    for bit in stream[:bits]:
        acc += "1" if bit else "0"
        if acc in decode:
            symbols.append(decode[acc])
            acc = ""
    if acc or len(symbols) != n:
        raise ValueError("Incomplete static codes")
    return table[symbols].astype(np.float64)

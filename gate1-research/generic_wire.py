"""Lossless reference records for the exact 512 B measurement path.

Every mode uses only its input byte stream, reset on each independent document.
This code deliberately has no language model or access to the vocabulary.
"""

import lzma
import struct
import zlib
from itertools import product

import binary_tree

CODECS = ("raw", "deflate", "lzma2", "ctw0", "ctw4", "ctw8", "ctw16")
OPTIONS = tuple(product(("signs", "both"), CODECS))
# version, option, n-1, record bytes, region bytes, sign bytes, order, rotation, schedule, spare
BITS = (5, 4, 10, 10, 10, 9, 4, 3, 8, 1)
VERSION = 22
HEADER = struct.Struct("<4sBBBBHHHHIIII")
CONFIG = [dict(id=lzma.FILTER_LZMA2, preset=3, dict_size=1 << 16)]


def fields(items):
    result = 0
    for v, n in zip(items, BITS, strict=True):
        if not 0 <= v < (1 << n):
            raise ValueError("Field too wide")
        result = (result << n) + v
    return result.to_bytes(8, "big")


def unpack(head):
    if len(head) != 8:
        raise ValueError("Wrong length")
    v = int.from_bytes(head, "big")
    record = []
    for n in reversed(BITS):
        record.append(v % (1 << n))
        v >>= n
    return tuple(reversed(record))


def compress(method, data):
    if method == "raw":
        return data
    if method == "deflate":
        c = zlib.compressobj(9, wbits=-15)
        return c.compress(data) + c.flush()
    if method == "lzma2":
        return lzma.compress(data, format=lzma.FORMAT_RAW, filters=CONFIG)
    if method not in CODECS:
        raise ValueError("Unknown algorithm")
    return binary_tree.encode(data, int(method[3:]))


def decompress(method, data, n):
    if method == "raw":
        out = data
    elif method == "deflate":
        d = zlib.decompressobj(wbits=-15)
        out = d.decompress(data, n + 1)
        if not d.eof or d.unused_data or d.unconsumed_tail:
            raise ValueError("Wrong final DEFLATE state")
    elif method == "lzma2":
        d = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=CONFIG)
        out = d.decompress(data, max_length=n + 1)
        if not d.eof or d.unused_data:
            raise ValueError("Wrong final LZMA state")
    elif method in CODECS:
        out = binary_tree.decode(data, int(method[3:]), n)
    else:
        raise ValueError("Unknown algorithm")
    if len(out) != n:
        raise ValueError("Wrong output size")
    return out


def check(head, body):
    return zlib.crc32(body, zlib.crc32(head)).to_bytes(4, "big")


def encode(packet, region, method):
    if len(packet) < 32:
        raise ValueError("Incomplete source")
    magic, v, _, level, tag, n, cap, size, schedule, k, count, opt, crc = HEADER.unpack_from(packet)
    body = packet[32:]
    if (
        magic != b"VAM1"
        or v != 1
        or opt != 2
        or len(packet) != cap
        or size != len(body)
        or count % 8
        or count // 8 + k != size
        or not 0 < k <= size
        or crc != zlib.crc32(body, zlib.crc32(packet[:28]))
    ):
        raise ValueError("Invalid source or additional measurements")
    option = OPTIONS.index((region, method))
    start = k if region == "signs" else 0
    stored = body[:start] + compress(method, body[start:])
    head = fields(
        (VERSION, option, n - 1, len(stored) + 12, k, count // 8, tag, level, schedule, 0)
    )
    return head + check(head, stored) + stored


def decode(packet):
    head = packet[:8]
    ver, option, n, cap, k, b, tag, level, schedule, pad = unpack(head)
    stored = packet[12:]
    if (
        ver != VERSION
        or option >= len(OPTIONS)
        or cap != len(packet)
        or k == 0
        or pad
        or tag >= 13
        or level >= 5
        or schedule >= 252
        or b * 8 > 48 * (n + 1)
        or packet[8:12] != check(head, stored)
    ):
        raise ValueError("Unknown or corrupt control")
    scope, method = OPTIONS[option]
    start = k if scope == "signs" else 0
    if start > len(stored):
        raise ValueError("Short region sequence")
    body = stored[:start] + decompress(method, stored[start:], k + b - start)
    # Return the normalized angular format, with no tail and the common measurement profile.
    f = HEADER.pack(
        b"VAO1", 1, 0, level, tag, n + 1, len(body) + 32, len(body), schedule, k, b * 8, 0, 0
    )
    crc = zlib.crc32(body, zlib.crc32(f[:28]))
    return f[:28] + crc.to_bytes(4, "little") + body

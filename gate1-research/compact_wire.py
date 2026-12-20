"""One 96-bit envelope for both causal and prefix probability models.

The decoder reconstructs the expanded checksum after it has decoded every
measurement. The checksum only accepts or rejects that single reconstruction.
"""

import zlib

import numpy as np
from angular_wire import read
from cavity_wire import predict
from qa_wire import HEADER, MAX_SIGNS
from refresh_wire import stream
from refresh_wire import write as filtered
from sign_packet import GUIDES, MODES, WIDTHS, code, layout, raw
from sign_packet import write as prefix
from sign_refresh import PROGRAMS
from string_wire import KEYS
from text_constraint import best_path

SIZE = 12
SAVED = 32 - SIZE
VERSION = 21
BITS = (5, 3, 3, 3, 4, 10, 9, 8, 10, 9)
MODES_ALL = tuple((g, None) for g in PROGRAMS) + MODES


def pack(values):
    word = 0
    for v, b in zip(values, BITS, strict=True):
        if not isinstance(v, int) or not 0 <= v < (1 << b):
            raise ValueError("Field exceeds declared range")
        word = (word << b) | v
    return word.to_bytes(8, "big")


def unpack(header):
    if len(header) != 8:
        raise ValueError("Wrong packed header length")
    word = int.from_bytes(header, "big")
    rev = []
    for b in reversed(BITS):
        rev.append(word % (1 << b))
        word >>= b
    return tuple(reversed(rev))


def fields(method, setting, level, order, n, cap, schedule, k, count):
    if (
        (method, setting) not in MODES_ALL
        or count % 8
        or not 0 <= count <= MAX_SIGNS * n
        or n < 2
        or k + SIZE > cap
    ):
        raise ValueError("Unsupported profile")
    policy = 0 if setting is None else 1 + WIDTHS.index(setting)
    index = (PROGRAMS if setting is None else GUIDES).index(method)
    return pack((VERSION, policy, index, level, order, n - 1, cap - 1, schedule, k - 1, count // 8))


def checksum(head, payload, expanded_crc):
    return zlib.crc32(payload, zlib.crc32(head, expanded_crc)).to_bytes(4, "big")


def write(angular, p, public, method, cap, setting=None):
    if not SIZE <= cap <= 512:
        raise ValueError("Cap outside compact range")
    if setting is None:
        packet, debit = filtered(angular, p, public, method, cap + SAVED)
    else:
        packet, debit = prefix(angular, p, public, method, setting, cap + SAVED)
    f = HEADER.unpack_from(packet)
    payload = packet[32:]
    head = fields(method, setting, f[3], f[4], f[5], cap, f[8], f[9], f[10])
    data = head + checksum(head, payload, f[11]) + payload
    if (
        len(data) != cap
        or 8 * (cap - SIZE - debit["regions"]) != debit["interval"] + debit["prefix"]
    ):
        raise ValueError("Bad compressed debit")
    return data, dict(debit, header=SIZE)


def header(data):
    if len(data) < SIZE:
        raise ValueError("Truncated header")
    ver, policy, index, level, order, n, cap, schedule, k, count = unpack(data[:8])
    n, cap, k, count = n + 1, cap + 1, k + 1, count * 8
    if ver != VERSION or policy > len(WIDTHS) or cap != len(data):
        raise ValueError("Bad header or length")
    method = (PROGRAMS if policy == 0 else GUIDES)[index]
    setting = None if policy == 0 else WIDTHS[policy - 1]
    if fields(method, setting, level, order, n, cap, schedule, k, count) != data[:8]:
        raise ValueError("Noncanonical header")
    f = [b"", 1, 0, level, order, n, cap + SAVED, cap - SIZE, schedule, k, count, 0, 0]
    return f, method, setting


def restore(data, p, public):
    f, method, setting = header(data)
    k, count = f[9:11]
    payload = data[SIZE:]
    if setting is None:
        base = raw(f, payload[:k])
        width = 8 * (len(payload) - k)
        bits, _, info, q = stream(
            base, p, public, method, count, width, index=int.from_bytes(payload[k:], "big")
        )
    else:
        literal, width = layout(f, setting, f[6])
        off = k + literal
        base = raw(f, payload[:off])
        if width:
            bits, _, info = code(
                base, p, public, method, width, count, index=int.from_bytes(payload[off:], "big")
            )
        else:
            bits = payload[k:off]
            info = dict(prefix=literal * 8, extra=0, interval=0, calls=0, spare=0.0)
        q = None
    if len(bits) * 8 != count or checksum(data[:8], payload, zlib.crc32(bits)) != data[8:SIZE]:
        raise ValueError("Invalid restored stream")
    expanded = raw(f, payload[:k] + bits)
    pkt = read(expanded, p)
    if q is None:
        q, meta = predict(KEYS[method], pkt, p, public)
        info["endpoint_calls"] = meta["calls"]
    return expanded, pkt, q, info


def decode(data, p, public, transitions):
    expanded, pkt, q, info = restore(data, p, public)
    groups = p["groups"][pkt["g"]]
    choice, ok = best_path(q, groups, transitions)
    return groups[np.arange(len(groups)), choice], expanded, dict(**info, feasible=bool(ok))

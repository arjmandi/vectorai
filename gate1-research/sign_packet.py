"""Compress an angular observation stream with a shared causal probability model.

A record carries ordered regions, an optional raw prefix and a binary interval.
No target states, lexical choices or answers enter the probability model.
"""

import zlib

import numpy as np
from angular_wire import MAGIC as BASE
from angular_wire import inspect, read
from cavity_wire import predict
from qa_wire import HEADER, MAX_SIGNS
from sign_interval import Interval
from sign_stream import confidence, initialize, mixture, route, update
from string_wire import KEYS, decode_choice
from turn_planes import GRID
from turn_wire import finish, values

MAGIC = b"VAS6"
GUIDES = ("single", "field", "prior", "stack", "phase", "time", "long", "frozen")
WIDTHS = (0, 512, 768, -1, 256)
MODES = tuple((guide, width) for guide in GUIDES for width in WIDTHS)


def raw(f, data):
    r = list(f)
    if r[9] > len(data):
        raise ValueError("Missing regions")
    r[0], r[2], r[11] = BASE, 0, 0
    r[6], r[7], r[10] = len(data) + 32, len(data), 8 * (len(data) - r[9])
    packet = finish(r, data)
    inspect(packet)
    return packet


def layout(f, width, cap):
    space = cap - 32 - f[9]
    if width == -1:
        width = 8 * space
    if not 0 <= width <= 8 * space or width % 8:
        raise ValueError("Sign coding budget does not fit")
    return space - width // 8, width


def code(base, p, public, guide, width, count, *, measured=None, index=None):
    if (measured is None) == (index is None):
        raise ValueError("Expected signs or an interval")
    f, body = inspect(base)
    known = f[10]
    if not known <= count <= MAX_SIGNS * f[5] or count % 8 or known % 8 or width % 8:
        raise ValueError("Invalid sign count")
    observed = np.unpackbits(np.frombuffer(body[f[9] :], dtype="u1"), bitorder="little")
    if measured is None:
        bits = np.zeros(count, "u1")
        bits[:known] = observed
    else:
        bits = np.unpackbits(np.frombuffer(measured, dtype="u1"), bitorder="little")
        if len(bits) != count or not np.array_equal(bits[:known], observed):
            raise ValueError("Sign prefix changed")
    pre = read(base, p)
    q = values(p, pre["g"], pre["level"], pre["gain"])
    prob, info = predict(KEYS[guide], pre, p, public)
    weights = initialize(prob, q["valid"])
    table = confidence()
    grid = np.rint(q["expected"] * GRID).astype("i4")
    interval = Interval(width)
    checkpoint = (known, 0, float(width))

    def visit(j, i, a, c):
        nonlocal checkpoint
        for offset in range(len(i)):
            pos = j + offset
            if pos < known:
                continue
            row = i[offset]
            delta = grid[row, :, a[offset]] - c[offset]
            z = table[np.clip(delta, -8192, 8192) + 8192]
            ones = mixture(weights[row], z)
            if measured is None:
                bits[pos] = interval.read(ones, index)
            else:
                interval.observe(ones, int(bits[pos]))
            weights[row] = update(weights[row], z, int(bits[pos]))
            if (pos + 1) % 8 == 0:
                if not interval.exists():
                    if measured is None:
                        raise ValueError("Invalid path")
                    return None
                checkpoint = (pos + 1, interval.first(), interval.spare_bits())
        return bits[j : j + len(i)]

    route(q, pre["gain"], count, pre["profile"], pre["shift"], pre["divisor"], visit)
    size, chosen, spare = checkpoint
    if measured is None and (size != count or not interval.canonical(index)):
        raise ValueError("Noncanonical entropy stream")
    expanded = np.packbits(bits[:size], bitorder="little").tobytes()
    return (
        expanded,
        chosen,
        dict(prefix=known, extra=size - known, interval=width, calls=info["calls"], spare=spare),
    )


def write(angular, p, public, guide, setting, cap):
    f, body = inspect(angular)
    if (guide, setting) not in MODES or len(angular) < cap or f[10] % 8 or f[2] or f[11]:
        raise ValueError("Invalid source packet")
    k = f[9]
    prefix, width = layout(f, setting, cap)
    payload = body[: k + prefix]
    base = raw(f, payload)
    if width:
        extended, index, info = code(base, p, public, guide, width, f[10], measured=body[k:])
        payload += index.to_bytes(width // 8, "big")
    else:
        extended = payload[k:]
        info = dict(prefix=prefix * 8, extra=0, interval=0, calls=0, spare=0.0)
    h = list(f)
    h[0], h[2] = MAGIC, MODES.index((guide, setting))
    h[6], h[7], h[10], h[11] = cap, len(payload), len(extended) * 8, zlib.crc32(extended)
    if len(payload) + 32 != cap:
        raise ValueError("Wrong debit")
    return finish(h, payload), dict(header=32, regions=k, signs=h[10], padding=0, **info)


def restore(data, p, public):
    if len(data) < 32:
        raise ValueError("Missing header")
    f = list(HEADER.unpack_from(data))
    if (
        f[0] != MAGIC
        or f[2] >= len(MODES)
        or f[6] != len(data)
        or f[7] != len(data) - 32
        or finish(f, data[32:]) != data
    ):
        raise ValueError("Damaged record")
    guide, setting = MODES[f[2]]
    k = f[9]
    prefix, width = layout(f, setting, len(data))
    off = 32 + k + prefix
    base = raw(f, data[32:off])
    if width:
        index = int.from_bytes(data[off:], "big")
        extended, _, info = code(base, p, public, guide, width, f[10], index=index)
    else:
        extended = data[32 + k :]
        info = dict(prefix=prefix * 8, extra=0, interval=0, calls=0, spare=0.0)
    if len(extended) * 8 != f[10] or zlib.crc32(extended) != f[11]:
        raise ValueError("Inconsistent recovered measurements")
    return raw(f, data[32 : 32 + k] + extended), guide, info


def decode(data, p, public, transitions):
    angular, guide, info = restore(data, p, public)
    pkt = read(angular, p)
    q, stats = predict(KEYS[guide], pkt, p, public)
    y, ok = decode_choice(q, None, p["groups"][pkt["g"]], transitions, guide, "valid")
    return y, angular, dict(**info, feasible=bool(ok), endpoint_calls=stats["calls"])

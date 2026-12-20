"""Replace the last K angular signs with K contextual measurements. One paid header."""

import numpy as np
from angular_wire import MAGIC as BASE
from angular_wire import inspect, read
from modifier_wire import header
from qa_wire import HEADER
from sketch_geometry import transform
from turn_wire import finish

MAGIC = b"VAJ1"
RATES = (16, 32, 64, 128)
MODES = ("axis", "mixed")
VANILLA = ("linear", "single", "frozen", "stack", "phase", "field", "long")
RULES = (*VANILLA, "rescore", *("clash_" + k for k in (*VANILLA, "rescore")))


def prefix(buf, k):
    fields, body, tail, _ = header(buf)
    if (
        k not in RATES
        or k > fields[5]
        or fields[10] < k
        or tail
        or fields[10] % 8
        or fields[6] != 32 + len(body)
    ):
        raise ValueError("Not a full angular budget")
    fields[0], fields[2], fields[11] = BASE, 0, 0
    fields[6] -= k // 8
    fields[7] -= k // 8
    fields[10] -= k
    pkt = finish(fields, body[: -k // 8])
    inspect(pkt)
    return pkt


def write(base, h, axes, mode, rule):
    f, b = inspect(base)
    fields = list(f)
    k = len(axes.positions)
    if k not in RATES or k > fields[5] or len(base) != 32 + len(b) or fields[10] % 8:
        raise ValueError("Incompatible prefix")
    fields[0], fields[2] = MAGIC, RULES.index(rule)
    fields[11] = 2 * RATES.index(k) + MODES.index(mode)
    fields[6] += k // 8
    fields[7] += k // 8
    y = transform(k, mode) @ axes.coordinates(h)
    if not np.isfinite(y).all():
        raise ValueError("Invalid contextual coordinates")
    w = finish(fields, b + np.packbits(y >= 0, bitorder="little").tobytes())
    return w, dict(
        header=32,
        regions=fields[9],
        angles=fields[10],
        contextual=k,
        padding=0,
        rounding=0,
        margin=float(np.abs(y).min()),
    )


def parse(w, p):
    if len(w) < 32:
        raise ValueError("Short header")
    f = list(HEADER.unpack_from(w))
    if (
        f[0] != MAGIC
        or f[2] >= len(RULES)
        or f[11] >= 2 * len(RATES)
        or f[6] != len(w)
        or f[7] != len(w) - 32
    ):
        raise ValueError("Wrong packet")
    if finish(f, w[32:]) != w:
        raise ValueError("Damaged packet")
    k, mode, rule = RATES[f[11] // 2], MODES[f[11] % 2], RULES[f[2]]
    if k > f[5] or f[10] % 8 or f[9] + (k + f[10]) // 8 != f[7]:
        raise ValueError("Uncharged measurements")
    n = k // 8
    f[6] -= n
    f[7] -= n
    f[0], f[2], f[11] = BASE, 0, 0
    packet = read(finish(f, w[32:-n]), p)
    signs = 2 * np.unpackbits(np.frombuffer(w[-n:], dtype="u1"), bitorder="little").astype("f8") - 1
    return packet, transform(k, mode), signs, mode, rule

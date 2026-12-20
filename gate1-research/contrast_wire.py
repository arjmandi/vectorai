"""On-wire header and contextual comparison payload. Reader constructs all planes anew."""

import numpy as np
from angular_wire import MAGIC as BASE
from angular_wire import inspect
from contrast_frame import evaluate, prepare
from qa_wire import HEADER
from turn_wire import finish

MAGIC = b"VAZ1"
WIDTHS = (32, 64, 96, 128, 160, 192, 224, 256)
DEPTHS = (1, 2, 3)
GUIDES = ("single", "field", "prior", "stack", "phase", "time", "long", "frozen")
CHOICES = tuple((guide, d) for guide in GUIDES for d in DEPTHS)


def packet(base, guide, depth, width, bits):
    if (guide, depth) not in CHOICES or width not in WIDTHS:
        raise ValueError("Invalid layout")
    if len(bits) != width or not np.isin(bits, [0, 1]).all():
        raise ValueError("Wrong signs")
    first, b = inspect(base)
    f = list(first)
    if f[10] % 8 or f[7] != len(base) - 32 or width > depth * f[5]:
        raise ValueError("Incompatible prefix")
    f[0], f[2], f[11] = MAGIC, CHOICES.index((guide, depth)), WIDTHS.index(width)
    f[6] += width // 8
    f[7] += width // 8
    return finish(f, b + np.packbits(bits, bitorder="little").tobytes())


def parse(w):
    if len(w) < 32:
        raise ValueError("No dimensions")
    f = list(HEADER.unpack_from(w))
    if (
        f[0] != MAGIC
        or f[2] >= len(CHOICES)
        or f[11] >= len(WIDTHS)
        or f[6] != len(w)
        or f[7] != len(w) - 32
        or finish(f, w[32:]) != w
    ):
        raise ValueError("Damaged comparison packet")
    guide, depth = CHOICES[f[2]]
    width = WIDTHS[f[11]]
    if width > depth * f[5] or f[10] % 8 or 8 * f[7] != 8 * f[9] + f[10] + width:
        raise ValueError("Uncharged comparisons")
    n = width // 8
    f[0], f[2], f[11] = BASE, 0, 0
    f[6] -= n
    f[7] -= n
    base = finish(f, w[32:-n])
    inspect(base)
    return (
        base,
        guide,
        depth,
        width,
        np.unpackbits(np.frombuffer(w[-n:], dtype="u1"), bitorder="little"),
    )


def encode(base, assets, guide, depth, width, h):
    frame = prepare(base, assets, guide, depth, width)
    if h.ndim != 2 or len(h) != len(frame.labels) or not np.isfinite(h).all():
        raise ValueError("Wrong target")
    _, bits, axes = evaluate(frame, h=h)
    result = packet(base, guide, depth, width, bits)
    f, _ = inspect(base)
    return result, dict(
        header=32,
        regions=f[9],
        angles=f[10],
        extra=width,
        padding=0,
        min_margin=float(min(abs(u @ h[j] - c) / scale for j, u, c, scale in axes)),
    )


def restore(data, assets):
    base, guide, depth, width, bits = parse(data)
    frame = prepare(base, assets, guide, depth, width)
    est, debit, axes = evaluate(frame, payload=bits)
    if not np.array_equal(bits, debit):
        raise ValueError("Restore mismatch")
    return est, frame, axes

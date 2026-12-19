"""Allocate a passage's finite bit budget over the directions of real questions."""

import numpy as np

from .vertex_bits import RMS, distribute
from .vertex_data import D


def length(n, bits):
    if not 0 < n <= 65535 or not 0 < bits <= D * 8:
        raise ValueError("Check number of coefficients")
    return 7 * D + (n * bits + 7) // 8


def axis_code(slopes, atlas, budget):
    """Fit the rounding scales before computing the final residual mean."""
    n = len(slopes)
    size = length(n, budget)
    if slopes.shape != (n, D) or not np.isfinite(slopes).all() or np.max(np.abs(slopes)) > 16:
        raise ValueError("Check corrections")
    average = slopes.mean(0, dtype=float).astype("<f4")
    x = (slopes.astype(float) - average) @ atlas.rotate
    std = np.sqrt(np.mean(x * x, axis=0))
    widths = distribute((std * atlas.multipliers) ** 2, budget)
    scales = np.zeros(D, "<f2")
    bits = []
    for k in range(1, 9):
        j = np.flatnonzero(widths == k)
        if not len(j):
            continue
        v = x[:, j]
        s = std[j] * RMS[k]
        center = ((1 << k) - 1) * 0.5
        for _ in range(6):
            z = np.rint(np.clip(v / np.maximum(s, 1e-14) + center, 0, 2 * center)) - center
            s = (z * v).sum(0) / (z * z).sum(0)
        scales[j] = s
        step = scales[j].astype(float)
        labels = np.rint(np.clip(v / np.maximum(step, 1e-14) + center, 0, 2 * center)).astype("u1")
        planes = (labels[:, :, None] >> np.arange(k, dtype="u1")) & 1
        bits.append(planes.ravel())
    body = np.packbits(np.concatenate(bits), bitorder="little")
    packet = average.tobytes() + widths.tobytes() + scales.tobytes() + body.tobytes()
    if len(packet) != size:
        raise ArithmeticError("Wrong length for grid")
    return packet


def axis_decode(reader, atlas, n, budget):
    length(n, budget)
    average = reader.array("<f4", D)
    widths = reader.array("u1", D)
    scale = reader.array("<f2", D).astype("f")
    if (
        widths.max() > 8
        or int(widths.sum()) != budget
        or scale.min() < 0
        or np.any(scale[widths == 0] != 0)
    ):
        raise ValueError("Bad correction scales")
    packed = reader.array("u1", (n * budget + 7) // 8)
    bits = np.unpackbits(packed, bitorder="little")
    p = 0
    z = np.zeros((n, D), "f")
    for k in range(1, 9):
        j = np.flatnonzero(widths == k)
        if not len(j):
            continue
        m = n * len(j) * k
        digit = bits[p : p + m].reshape(n, len(j), k)
        a = np.sum(digit << np.arange(k, dtype="u1"), axis=2, dtype="u1")
        z[:, j] = (a.astype("f") - ((1 << k) - 1) * 0.5) * scale[j]
        p += m
    if p != n * budget or bits[p:].any():
        raise ValueError("Nonzero padding")
    # Use one canonical working representation for both writer and reader.
    return z @ atlas.rotate.T + average

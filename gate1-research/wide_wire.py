"""Two-level public maximum-margin planes, with new versioned signs."""

import numpy as np
from contrast_frame import prepare
from contrast_wire import MAGIC as OLD
from contrast_wire import packet, parse
from qa_wire import HEADER
from turn_wire import finish
from wide_plane import path

MAGIC = b"VAZ2"


def version(data, source, dest):
    if len(data) < 32:
        raise ValueError("Missing header")
    f = list(HEADER.unpack_from(data))
    if f[0] != source or f[6] != len(data) or finish(f, data[32:]) != data:
        raise ValueError("Damaged input")
    f[0] = dest
    return finish(f, data[32:])


def measure(frame, h):
    if h.shape != (len(frame.labels), frame.features.shape[2]) or not np.isfinite(h).all():
        raise ValueError("Wrong target")
    code = []
    for j in frame.site:
        n = int(frame.order[j])
        code.extend(path(frame.features[j, : 1 << n], target=h[j])[1])
    return np.asarray(code, dtype="u1")


def write(base, assets, guide, width, h):
    frame = prepare(base, assets, guide, 2, width)
    bits = measure(frame, h)
    return version(packet(base, guide, 2, width, bits), OLD, MAGIC)


def restore(data, assets):
    base, guide, d, width, bits = parse(version(data, MAGIC, OLD))
    if d != 2:
        raise ValueError("Incompatible depth")
    frame = prepare(base, assets, guide, 2, width)
    chosen = frame.labels[:, 0].copy()
    offset = 0
    for j in frame.site:
        n = int(frame.order[j])
        k = path(frame.features[j, : 1 << n], signs=bits[offset : offset + n])[0]
        chosen[j] = frame.labels[j, k]
        offset += n
    if offset != len(bits):
        raise ValueError("Trailing signs")
    return chosen, frame

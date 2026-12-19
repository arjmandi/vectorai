"""Adaptive angular measurements with a small public set of translated planes."""

import numpy as np
from qa_rate import BINARY, UNIT, apportion
from turn_planes import GRID, MAX, butterfly, table


def acquire(
    q,
    level,
    gain,
    count,
    profile,
    shift,
    *,
    x=None,
    bits=None,
    extra=None,
    next_planes=0,
    divisor=2,
):
    """Integer scheduling, measuring at most once per axis and site.

    Offsets and positions are recomputable from the public constants, header and earlier bits.
    """
    if (x is None) == (bits is None):
        raise ValueError("Provide either measurements or a bitstream")
    valid = q["valid"]
    n = len(valid)
    if divisor < 0:
        raise ValueError("Invalid batch")
    batch = (n + divisor - 1) // divisor if divisor else 1
    if (
        shift not in (0, 384, 768)
        or not 0 <= count <= MAX * n
        or profile not in ("active", "broad")
    ):
        raise ValueError("Bad angular configuration")
    if x is None:
        if len(bits) != count or not ((bits == 0) | (bits == 1)).all():
            raise ValueError("Malformed measurements")
    else:
        z = butterfly(x, level)[:, 0] / np.sqrt(2.0**level)
        if z.shape != (n, MAX) or not np.isfinite(z).all():
            raise ValueError("Bad continuous input")
        bits = np.empty(count, "u1")
    initial = q["hist"] + 1 if extra is None else extra
    if profile == "broad":
        initial = np.rint(np.sqrt(initial)).astype("i8")
    mass = apportion(initial * valid, valid)
    t = np.rint(q["expected"] * GRID).astype("i4")
    cdf = table(gain)
    offsets = np.array((0, shift, -shift) if shift else (0,), dtype="i4")
    props = [cdf[np.clip(t - a, -8192, 8192) + 8192] for a in offsets]
    squared = [(p.astype("i4") ** 2) for p in props]
    used = np.zeros((n, MAX), bool)
    signs = np.zeros((n, MAX), "i1")
    center = np.zeros((n, MAX), "i4")
    best = np.empty((n, MAX), "i8")
    which = np.empty((n, MAX), "i1")
    where = np.empty(n, "i8")
    rank = np.empty(n, "i8")

    def update(a):
        u = mass[a]
        for j, (f, f2) in enumerate(zip(props, squared, strict=True)):
            first = np.einsum("ni,nij->nj", u, f[a])
            score = UNIT * np.einsum("ni,nij->nj", u, f2[a]) - first * first
            if j == 0:
                best[a] = score
                which[a] = 0
            else:
                win = score > best[a]
                best[a] = np.maximum(best[a], score)
                which[a] = np.where(win, j, which[a])
        best[a] = np.where(used[a], -1, best[a])
        where[a] = best[a].argmax(1)
        rank[a] = best[a].max(axis=1)

    update(slice(None))
    j = 0
    while j < count:
        m = min(batch, count - j, int((rank >= 0).sum()))
        if m <= 0:
            raise RuntimeError("Insufficient unobserved planes")
        a = np.argsort(-rank, kind="stable")[:m] if m > 1 else np.array([rank.argmax()])
        b = where[a]
        c = offsets[which[a, b]]
        if x is not None:
            bits[j : j + m] = z[a, b] * GRID >= c
        flag = bits[j : j + m]
        used[a, b] = True
        signs[a, b] = flag.astype("i1") * 2 - 1
        center[a, b] = c
        prop = cdf[np.clip(t[a, :, b] - c[:, None], -8192, 8192) + 8192]
        mass[a] = apportion(mass[a] * np.where(flag[:, None], prop, BINARY - prop), valid[a])
        j += m
        if j < count or next_planes:
            update(a)
    if next_planes:
        where = best.argmax(1)
        rank = best[np.arange(n), where]
        if not 0 < next_planes <= int((rank >= 0).sum()):
            raise ValueError("Insufficient sites with unused planes")
        a = np.argsort(-rank, kind="stable")[:next_planes]
        b = where[a]
        c = offsets[which[a, b]]
        return signs, center, bits, (a, b, c)
    return signs, center, bits


def ll(q, s, c, slope):
    signed = (q["expected"] - c[:, None, :].astype("f4") / GRID) * s[:, None, :]
    return -(np.logaddexp(0.0, -slope * signed) - np.log(2.0)).sum(axis=2)

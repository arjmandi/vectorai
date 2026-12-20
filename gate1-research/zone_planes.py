"""An integer schedule with a decoded per-row choice of allowed test offsets."""

import numpy as np
from qa_rate import BINARY, UNIT, apportion
from turn_planes import GRID, MAX, butterfly, table

MASKS = ("all", "none", "first", "last", "even", "odd")
PLANS = tuple((a, k) for a in ("active", "broad") for k in MASKS)
STEPS = np.array([0, 384, -384], dtype=np.int32)


def enabled(groups, mask):
    g = np.asarray(groups)
    if g.ndim != 1 or not g.size or g.dtype.kind not in "iu" or (g < 0).any():
        raise ValueError("Invalid group sequence")
    n = g.size
    if mask in ("all", "none"):
        return np.full(n, mask == "all")
    if mask in ("first", "last"):
        return (np.arange(n) < (n + 1) // 2) == (mask == "first")
    if mask in ("even", "odd"):
        return g % 2 == int(mask == "odd")
    raise ValueError("Unknown offset mask")


def acquire(q, g, count, profile, mask, *, x=None, bits=None):
    if (x is None) == (bits is None):
        raise ValueError("Supply the writer input or the measured bits")
    ok = q["valid"]
    allow = enabled(g, mask)
    n = len(allow)
    if len(ok) != n or (profile, mask) not in PLANS or not 0 <= count <= MAX * n:
        raise ValueError("Invalid profile or observation count")
    if x is None:
        bits = np.asarray(bits)
        if bits.shape != (count,) or not np.isin(bits, [0, 1]).all():
            raise ValueError("Invalid input signs")
    else:
        z = butterfly(x, 1)[:, 0] / np.sqrt(2.0)
        if z.shape != (n, MAX) or not np.isfinite(z).all():
            raise ValueError("Bad directions")
        bits = np.empty(count, "u1")
    initial = q["hist"] + 1
    if profile == "broad":
        initial = np.rint(np.sqrt(initial)).astype("i8")
    mass = apportion(initial * ok, ok)
    # Share the previous integer likelihood, ordering and public thresholds.
    t = np.rint(q["expected"] * GRID).astype("i4")
    cdf = table(12)
    props = [cdf[np.clip(t - a, -8192, 8192) + 8192] for a in STEPS]
    sq = [v.astype("i4") ** 2 for v in props]
    signs = np.zeros((n, MAX), "i1")
    center = np.zeros((n, MAX), "i4")
    best = np.empty((n, MAX), "i8")
    option = np.zeros((n, MAX), "i1")
    axis = np.zeros(n, "i8")
    maximum = np.zeros(n, "i8")

    def refresh(rows):
        m = mass[rows]
        for j, (prop, p2) in enumerate(zip(props, sq, strict=True)):
            first = np.einsum("ni,nij->nj", m, prop[rows])
            score = UNIT * np.einsum("ni,nij->nj", m, p2[rows]) - first * first
            if j == 0:
                best[rows] = score
                option[rows] = 0
            else:
                win = (score > best[rows]) & allow[rows, None]
                best[rows] = np.where(win, score, best[rows])
                option[rows] = np.where(win, j, option[rows])
        best[rows] = np.where(signs[rows] != 0, -1, best[rows])
        axis[rows] = best[rows].argmax(1)
        maximum[rows] = best[rows].max(axis=1)

    refresh(np.arange(n))
    k = 0
    while k < count:
        width = min((n + 127) // 128, count - k, int((maximum >= 0).sum()))
        if width <= 0:
            raise ValueError("Exhausted available planes")
        r = np.argsort(-maximum, kind="stable")[:width]
        b = axis[r]
        a = STEPS[option[r, b]]
        if x is not None:
            bits[k : k + width] = z[r, b] * GRID >= a
        u = bits[k : k + width]
        signs[r, b] = u.astype("i1") * 2 - 1
        center[r, b] = a
        prop = cdf[np.clip(t[r, :, b] - a[:, None], -8192, 8192) + 8192]
        mass[r] = apportion(mass[r] * np.where(u[:, None], prop, BINARY - prop), ok[r])
        k += width
        if k < count:
            refresh(r)
    if (center[~allow] != 0).any() or np.count_nonzero(signs) != count:
        raise ArithmeticError("Incorrect schedule")
    return signs, center, bits

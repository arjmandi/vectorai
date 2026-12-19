"""Conservative first-three sets for every fine read from an immutable passage index."""

import numpy as np

from .grid_limit import clip, down, plus, point, ratio, times, up, validate
from .response_audit import BINS, CAP, check, decode, normalized

# Twice the contract for rounded reductions, plus slack for calculating the guard itself.
GUARD = 2.0**-36
ADDR = 2.0**-34


def expand(x, spread):
    return down(x - spread), up(x + spread)


def combine(x, axis=1):
    check(x.dtype == np.float64 and x.shape[axis] <= 4096)
    return expand(x.sum(axis=axis), up(GUARD * (1.0 + abs(x).sum(axis=axis))))


def contraction(interval, y):
    validate(interval)
    lo, hi = interval
    check(y.dtype == lo.dtype and np.isfinite(y).all() and lo.shape[1] == y.shape[0] <= 4096)
    z = (lo + hi) * 0.5
    rad = up(np.maximum(z - lo, hi - z))
    check((rad >= 0.0).all())
    base = z @ y
    width = rad @ abs(y)
    norm = abs(z) @ abs(y)
    extra = up(GUARD * (2.0 + norm + width))
    return expand(base, up(width + extra))


def masses(gap, table):
    """Treat the stored gaps as fixed inputs, with an outward interpolation."""
    validate(table)
    check(gap.dtype == np.float64 and (gap >= 0).all() and table[0].shape == (BINS,))
    check((table[0] >= 0).all() and (table[1] <= 1.0).all())
    loc = np.minimum(gap, CAP) * ((BINS - 1) / CAP)
    ix = np.minimum(loc.astype(np.int32), BINS - 2)
    dx = loc - ix
    a, b = table
    left = times((a[ix], b[ix]), (down(1.0 - dx), up(1.0 - dx)))
    right = times((a[ix + 1], b[ix + 1]), point(dx))
    return clip(plus(left, right))


def response(gap, values, table):
    low, high = masses(gap, table)
    den = (combine(low)[0][:, None], combine(high)[1][:, None])
    result = ratio(contraction((low, high), values), den)
    validate(result)
    return result


def pooled(interval, ptr):
    validate(interval)
    lengths = np.diff(ptr)
    check(
        ptr[0] == 0 and ptr[-1] == len(interval[0]) and (lengths > 0).all() and max(lengths) <= 4096
    )

    def reduce(x):
        z = np.add.reduceat(x, ptr[:-1], axis=0)
        g = np.add.reduceat(abs(x), ptr[:-1], axis=0)
        return expand(z, up(GUARD * (1.0 + g)))

    return ratio(
        (reduce(interval[0])[0], reduce(interval[1])[1]), point(lengths[:, None].astype("d"))
    )


def project(code, rot):
    """The two stored fp32 factors are fixed. The same offset is removed for every passage."""
    unit = normalized(decode(code)).astype("d")
    r = rot.astype("d")
    check(unit.shape[1] == 384 and r.shape == (384, 384))
    # Cauchy bounds the absolute dot-product sum by four.
    check(np.max((unit * unit).sum(1)) < 2.0 and np.max((r * r).sum(1)) < 2.0)
    b = unit @ r.T
    offset = b.mean(0)
    check(abs(b).max() <= 3.0 and abs(offset).max() <= 3.0)
    return (b - offset).T.copy(), offset


def scores(question, projection):
    b, offset = projection
    check(len(offset) == b.shape[0] == question[0].shape[1])
    lo, hi = contraction(question, b)
    norm = np.maximum(abs(question[0]), abs(question[1])).sum(axis=1, keepdims=True)
    # Covers uncertainty in the projected coefficients and a small extra score allowance.
    guard = up(4 * ADDR * (1.0 + norm))
    final = down(lo - guard), up(hi + guard)
    validate(final)
    return final


def possible(score, k=3):
    validate(score)
    low, high = score
    check(low.ndim == 2 and 0 < k <= low.shape[1])
    threshold = np.partition(low, -k, axis=1)[:, -k]
    keep = high >= threshold[:, None]
    check((keep.sum(1) >= k).all())
    return keep


def verify(question, cosine, offset, box, selected):
    """Reconstruct comparable inner products from the actual cosine implementation."""
    raw = cosine * np.maximum(np.linalg.norm(question, axis=1, keepdims=True), 1.0e-8)
    raw -= (question @ offset)[:, None]
    lo, hi = box
    check(lo.shape == hi.shape == raw.shape and (raw >= lo).all() and (raw <= hi).all())
    mask = possible(box)
    check(selected.shape == (len(raw), 3) and np.take_along_axis(mask, selected, axis=1).all())
    return float(min((raw - lo).min(), (hi - raw).min()))

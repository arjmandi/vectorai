"""Length-dependent utility for answer words, and transport on finite source segments."""

from fractions import Fraction
from math import prod

import numpy as np
from scipy.signal import lfilter

from .guten import check

PIVOTS = (1, 2, 4, 8, 16, 32, 64)
ANCHORS = np.asarray(PIVOTS, "d")
CONDITIONS = ("lexical", "terminal", "raw", "changes", "transport")
ADJUST = ("fixed", "mean", "seven", "law")
SEED = 801729
COPIES = 3
SCALES = (3, 12)


def exact(n):
    check(isinstance(n, int) and n >= 1)
    return prod(Fraction(n - a, n + a) for a in PIVOTS)


def error(x):
    y = np.asarray(x, "d")
    check((y > 0).all() and np.isfinite(y).all())
    return ((y[..., None] - ANCHORS) / (y[..., None] + ANCHORS)).prod(-1)


def coefficients(m):
    """Cardinal rational functions. No Vandermonde or Cauchy solve at run time."""
    m = np.asarray(m, "d")
    check(np.isfinite(m).all() and (m > 0).all())
    rows = []
    for a in ANCHORS:
        x = ANCHORS[ANCHORS != a]
        factor = ((m[..., None] - x) / (m[..., None] + x)).prod(-1)
        rows.append((2 * a / (m + a)) * factor / np.prod((a - x) / (a + x)))
    return np.stack(rows, axis=-1)


def response(lengths):
    a = np.asarray(lengths, "d")
    check((a >= 1).all())
    return 1 / (a[..., None] + ANCHORS)


def validate(size=64):
    m = np.arange(1, size + 1)
    w = coefficients(m)
    y = w @ response(m).T
    target = 1 / (m[:, None] + m)
    rel = 1 - y / target
    v = error(m)
    proof = v[:, None] * v
    check((y > 0).all() and np.allclose(proof, rel, atol=2e-12, rtol=0.0))
    check(np.array_equal(coefficients(ANCHORS), np.eye(len(ANCHORS))))
    found, j = max((abs(exact(i)), i) for i in range(1, size + 1))
    check(abs(float(found) - np.max(abs(v))) < 1e-14)
    return dict(
        limit=size,
        pivots=len(PIVOTS),
        peak=j,
        epsilon=float(found),
        relative=float(found**2),
        roundoff=float(np.max(abs(rel - proof))),
        amplification=float(abs(w).sum(1).max()),
    )


def padded(values, group):
    v = np.asarray(values, "d")
    g = np.asarray(group)
    check(g.ndim == 1 and len(g) == len(v) and g[0] == 0 and (np.diff(g) >= 0).all())
    n = np.bincount(g)
    check((n > 0).all())
    pos = np.arange(len(g)) - np.repeat(np.cumsum(n) - n, n)
    out = np.zeros((len(n), n.max(), v.shape[-1]))
    out[g, pos] = v
    return out, pos, n


def carry(values, group, width):
    """One unit of constant drive at each word. Reset the state at each physical start."""
    check(width > 0)
    x, i, _ = padded(values, group)
    b = -np.expm1(-1 / width)
    a = np.exp(-1 / width)
    left = lfilter([b], [1.0, -a], x, axis=1)
    right = lfilter([b], [1.0, -a], x[:, ::-1], axis=1)[:, ::-1]
    return left[group, i], right[group, i]


def direct(values, group, width):
    out = np.empty_like(values, dtype="d")
    back = np.empty_like(out)
    for k in np.unique(group):
        v = values[group == k]
        x = np.arange(len(v))
        mat = -np.expm1(-1 / width) * np.tril(np.exp(-abs(x[:, None] - x) / width))
        out[group == k] = mat @ v
        back[group == k] = mat.T @ v
    return out, back


def smooth(values, group, width):
    """Symmetric conventional moving average with clipped boundary windows."""
    x, i, n = padded(values, group)
    s = np.pad(x.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    a = np.maximum(0, i - width)
    b = np.minimum(n[group], i + width + 1)
    return (s[group, b] - s[group, a]) / (b - a)[:, None]


def training_counts(terms, ranks, q, ref):
    from collections import Counter

    gold = Counter(ref)
    y = np.fromiter((gold[t] for t in terms), int, count=len(terms)) >= ranks
    lens = np.array([max(1, len(ref)), max(1, sum(w not in q for w in ref))], "i")
    check(len(ranks) == len(terms) and (ranks >= 1).all() and (ranks <= COPIES).all())
    return y.astype("i1"), lens


def clamp(prob, ranks):
    z = np.clip(np.asarray(prob, "d"), 0, 1)
    check(np.isfinite(z).all() and z.ndim == 1)
    for j in range(2, COPIES + 1):
        ids = np.flatnonzero(ranks == j)
        check((ids > 0).all() and (ranks[ids - 1] == j - 1).all())
        z[ids] = np.minimum(z[ids], z[ids - 1])
    return z

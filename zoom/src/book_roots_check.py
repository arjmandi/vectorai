"""Independent arithmetic verification. Only the threshold proposal uses libm."""

import numpy as np

from .book_roots import check

W = np.array([0.7, 0.1, 0.1, 0.1], dtype="f").astype("d")
GUARD = 1e-12


def value(x):
    """Absolute error allowance in BOOK-ROOTS-CHECK.md."""
    check(x.dtype == np.dtype(float))
    r = np.abs(x) * 0.25
    check((r <= 0.74).all() and ((r > 1e-200) | (r == 0)).all())
    p = np.ones_like(r)
    for j in range(16, 0, -1):
        p = 1 + (r / j) * p
    for _ in range(3):
        p = p * p
    return np.copysign(1 - 2 / (1 + p), x)


def gap(base, edges, t):
    v = value(base.astype("d") + 0.45 * t[:, None])
    out = W[0] * v[:, edges[:, 0]]
    for j in range(1, 4):
        out += W[j] * v[:, edges[:, j]]
    return out - t[:, None]


def certificate(base, edges, ids, radius=1e-10):
    n, m = base.shape
    k = ids.shape[1]
    check(0 < k < m and ids.shape == (n, k) and edges.shape == (m, 4))
    check(base.dtype == np.float32 and (np.abs(base) <= 2.5).all())
    check((np.diff(np.sort(ids.astype("i8"), axis=1), axis=1) > 0).all())
    check(ids.min() >= 0 and ids.max() < m and edges.min() >= 0 and edges.max() < m)
    check(np.array_equal(edges[:, 0], np.arange(m)))
    q = np.arange(n)
    last = ids[:, -1]
    bias = base[q[:, None], edges[last]].astype("d")
    # Propose a number only. All claims below depend on the algebraic sign checks.
    guess = np.zeros(n)
    for _ in range(48):
        guess = np.tanh(bias + 0.45 * guess[:, None]) @ W
    lo, hi = guess - radius, guess + radius
    check(np.all((lo >= -1) & (lo < hi) & (hi <= 1)))
    picked = np.zeros(base.shape, bool)
    picked[q[:, None], ids] = True
    a, i = np.nonzero(base == base[q, last, None])
    equal = np.zeros_like(picked)
    equal[a, i] = (
        np.sort(base[a[:, None], edges[i, 1:]], axis=1) == np.sort(bias[a, 1:], axis=1)
    ).all(1)
    check(equal[q, last].all())
    # All selected ties have smaller addresses than all rejected ties.
    diff = equal & ~picked
    check(not (picked & equal & np.maximum.accumulate(diff, axis=1)).any())
    pos = gap(base, edges, lo)
    neg = gap(base, edges, hi)
    lower_ok = np.where(equal, pos, np.where(picked, neg, -pos))
    upper_ok = -neg[q, last]
    margins = np.minimum(upper_ok, lower_ok.min(1))
    check(np.all(margins > GUARD), "uncertified", np.flatnonzero(margins <= GUARD)[:10])
    return dict(
        boundary_equal=diff.any(1).sum(),
        selected_ties=(picked & equal).sum(),
        omitted_ties=diff.sum(),
        checked_pairs=n * m,
        minimum_slack=margins.min(),
    )

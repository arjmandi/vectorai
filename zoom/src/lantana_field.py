"""Conditional response curves with exact Bernstein integration and a short menu."""

from functools import lru_cache
from math import comb

import numpy as np

from .azalea_scope import NEG
from .bluebell import terms
from .guten import check
from .lantana import MAX

STATS = {
    "geometry": 6,
    "single": 84,
    "edges": 84,
    "unordered": 36,
    "levels": 54,
    "means": 252,
    "sizes": 6 * (MAX + 1),
    "raw": 126,
    "signed": 42,
    "energy": 126,
    "shortcut": 126,
}
ERRORS = (
    "identity",
    "short_identity",
    "b",
    "a",
    "rms",
    "spread",
    "area_mean",
    "rms_mean",
    "spread_mean",
)


@lru_cache(maxsize=MAX + 1)
def gram(m):
    check(1 <= m <= MAX)
    d = m - 1
    return np.array(
        [
            [comb(d, k) * comb(d, j) / ((2 * d + 1) * comb(2 * d, k + j)) for j in range(m)]
            for k in range(m)
        ]
    )


@lru_cache(maxsize=MAX + 1)
def layout(m):
    check(0 <= m <= MAX)
    count = np.asarray([s.bit_count() for s in range(1 << m)], "i")
    columns = 1 << np.arange(m)
    levels = tuple(np.flatnonzero(count == k) for k in range(m + 1))
    without = tuple(np.array([ix[(ix & bit) == 0] for bit in columns]) for ix in levels[:-1])
    return columns, levels, without


def curves(z, m):
    """Average of the forced-in and forced-out outcomes over every other subset size."""
    check(z.ndim == 3 and z.shape[1] == 1 << m and 0 < m <= MAX)
    cols, _, without = layout(m)
    yes = []
    no = []
    for h in without:
        yes.append(z[:, h | cols[:, None]].mean(2))
        no.append(z[:, h].mean(2))
    return np.stack(yes, 2), np.stack(no, 2)


def sparse(z, m):
    """Compute from endpoints, singletons and omissions only."""
    if m <= 3:
        yes, no = curves(z, m)
        return yes - no
    cols, _, _ = layout(m)
    left = z[:, cols] - z[:, 0, None, :]
    right = z[:, -1, None, :] - z[:, ((1 << m) - 1) ^ cols]
    delta = z[:, -1] - z[:, 0]
    adjust = (delta - ((left + right) * 0.5).sum(1)) / m
    d = m - 1
    k = np.arange(m)[None, None, :, None]
    return (
        (1 - k / d) * left[:, :, None]
        + (k / d) * right[:, :, None]
        + adjust[:, None, None, :] * (6 * k * (d - k) / (d * (d - 1)))
    )


def moments(b):
    check(b.ndim == 4 and b.shape[1] == b.shape[2])
    g = gram(b.shape[1])
    a = b.mean(2)
    c = b - a[:, :, None, :]
    v = np.einsum("nikj,kl,nilj->nij", c, g, c, optimize=False)
    check(float(v.min()) >= -2e-10)
    std = np.sqrt(np.maximum(0.0, v))
    return a, np.hypot(a, std), std


def weights(d, question):
    q = terms(question)
    return np.asarray(
        [(int(bool(NEG.search(s))), len(q & terms(s)) / max(1, len(q))) for s in d.text], dtype="d"
    ).reshape(-1, 2)


def pool(x, w):
    """Reduce only the visible sentence axis with the same statistics in all arms."""
    cue = w[:, :, 0]
    overlap = w[:, :, 1]
    ix = np.argmax(overlap, axis=1)
    return np.concatenate(
        [
            x.mean(1),
            x.min(1),
            x.max(1),
            x.std(1),
            (x * cue[:, :, None]).mean(1),
            (x * overlap[:, :, None]).mean(1),
            x[np.arange(len(x)), ix],
        ],
        axis=1,
    )


def channels(x):
    check(x.ndim == 3 and x.shape[2] == 3 and np.isfinite(x).all())
    a = x.astype("d")
    prob = np.exp(a - a.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)
    return np.concatenate([prob, (a - a.mean(axis=2, keepdims=True)) / 4], axis=2)


def mixed(m, v, w):
    """v[request, visible submask, raw class], w[request, sentence, cue or overlap]."""
    z = channels(v)
    n = len(z)
    check(
        n > 0
        and z.shape == (n, 1 << m, 6)
        and w.shape == (n, m, 2)
        and (w >= 0).all()
        and (w <= 1).all()
    )
    cols, levels, _ = layout(m)
    result = {k: np.zeros((n, d), "d") for k, d in STATS.items()}
    error = np.zeros((n, len(ERRORS)), "d")
    sizes = np.stack([z[:, ix].mean(1) for ix in levels], axis=1)
    result["sizes"][:, : 6 * (m + 1)] = sizes.reshape(n, -1)
    result["unordered"] = np.concatenate(
        [
            z.mean(1),
            z.std(1),
            z.min(1),
            z.max(1),
            np.abs(z - z[:, :1]).mean(1),
            np.abs(z - z[:, -1:]).mean(1),
        ],
        axis=1,
    )
    low = np.stack([z[:, ix].min(1) for ix in levels], axis=1)
    high = np.stack([z[:, ix].max(1) for ix in levels], axis=1)
    result["levels"] = np.concatenate(
        [k for x in (sizes, low, high) for k in (x.mean(1), x.min(1), x.max(1))], axis=1
    )
    if m:
        cue = w[:, :, 0]
        overlap = w[:, :, 1]
        result["geometry"] = np.column_stack(
            [
                np.full(n, m),
                cue.sum(1),
                (overlap > 0).sum(1),
                overlap.mean(1),
                overlap.max(1),
                (cue * overlap).mean(1),
            ]
        )
        yes, no = curves(z, m)
        b = yes - no
        cheap = sparse(z, m)
        full = moments(b)
        small = moments(cheap)
        delta = z[:, -1] - z[:, 0]
        diffs = [np.abs(a - c) for a, c in zip(full, small, strict=True)]
        error = np.column_stack(
            [
                np.abs(full[0].sum(1) - delta).max(1),
                np.abs(small[0].sum(1) - delta).max(1),
                np.abs(b - cheap).max((1, 2, 3)),
                *(x.max((1, 2)) for x in diffs),
                *(x.mean((1, 2)) for x in diffs),
            ]
        )
        check((error[:, :2] < 2e-10).all() and (m > 3 or (error[:, 2:] == 0).all()))
        singleton = z[:, cols]
        omission = z[:, ((1 << m) - 1) ^ cols]
        result["single"] = pool(np.concatenate([singleton, omission], -1), w)
        result["edges"] = pool(np.concatenate([singleton - z[:, :1], z[:, -1:] - omission], -1), w)
        result["means"] = pool(
            np.concatenate(
                [k for x in (yes, no) for k in (x.mean(2), x.std(2), x[:, :, -1] - x[:, :, 0])], -1
            ),
            w,
        )
        result["raw"] = pool(np.concatenate([b[:, :, 0], b[:, :, -1], b.std(2)], -1), w)
        result["signed"] = pool(full[0], w)
        result["energy"] = pool(np.concatenate(full, -1), w)
        result["shortcut"] = pool(np.concatenate(small, -1), w)
        if m <= 3:
            check(np.array_equal(result["energy"], result["shortcut"]))
    check(all(u.shape == (n, STATS[k]) and np.isfinite(u).all() for k, u in result.items()))
    return result, error

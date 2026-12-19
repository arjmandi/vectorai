"""Condition per-passage scores on a fixed, charged set of observations."""

import numpy as np

from .whole_rank import local_maxsim

CHEAP = ("bm", "dense", "raw", "tfidf", "stem", "bigrams", "characters", "count", "summed", "rare")


def standard(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)


def rough(d):
    return standard(d["bm"]) + 2 * standard(d["dense"]) + standard(d["tfidf"])


def block(d):
    n, m = d["bm"].shape
    out = np.empty((n, m, len(CHEAP) * 4 + 4), "f")
    for slot, k in enumerate((*CHEAP, "approx")):
        x = rough(d) if k == "approx" else d[k]
        pos = slot * 4
        s = standard(x)
        out[:, :, pos] = x
        out[:, :, pos + 1] = s
        out[:, :, pos + 2] = s - s.max(axis=1, keepdims=True)
        out[:, :, pos + 3] = x.max(axis=1, keepdims=True)
    return out


def guides(approx, sizes, high=12, mid=20):
    """High-scoring proposals and length-stratified background outside that list."""
    lengths = np.asarray(sizes)
    n, m = approx.shape
    if (
        lengths.shape != (m,)
        or not np.isfinite(approx).all()
        or min(n, high, mid) < 1
        or m < high + mid
    ):
        raise ValueError("Invalid guide inputs")
    best = np.argsort(-approx, axis=1, kind="stable")[:, :high]
    remainder = np.ones_like(approx, bool)
    np.put_along_axis(remainder, best, False, axis=1)
    ordered = np.argsort(lengths, kind="stable")
    eligible = np.broadcast_to(ordered, (n, m))[remainder[:, ordered]].reshape(n, m - high)
    keep = ((np.arange(mid) + 0.5) * (m - high) / mid).astype(int)
    return np.column_stack((best, eligible[:, keep]))


def collect(a, idx):
    return a[np.arange(len(idx))[:, None], idx]


def channel(first, rest):
    """Summary parameters computed after disclosing both sets of reference rows."""
    first = np.asarray(first, dtype="f")
    rest = np.asarray(rest, dtype="f")
    if len(first) != len(rest) or first.shape[1] == 0 or rest.shape[1] == 0:
        raise ValueError("Missing guide set")

    def stats(x):
        m = x.mean(axis=1, keepdims=True)
        s = x.std(axis=1, keepdims=True)
        return m, np.maximum(s, 0.015)

    a, b = stats(rest)
    c, d = stats(rest.sum(-1, keepdims=True))
    e = first.max(axis=1, keepdims=True)
    f = first.sum(-1).max(axis=1)[:, None, None]
    g = first.mean(axis=1, keepdims=True)
    return a, b, c, d, e, f, g


def contrast(v, params):
    v = np.asarray(v, dtype="f")
    a, b, c, d, e, f, g = params
    marg = (v - a) / b
    lift = (v - g) / b
    diff = (v - e) / b
    y = v.sum(-1, keepdims=True)
    z = (y - c) / d
    peak = (y - f) / d

    def describe(x):
        return np.stack(
            [
                x.mean(-1),
                x.std(-1),
                x.max(-1),
                x.min(-1),
                np.maximum(x, 0).sum(-1),
                np.minimum(x, 0).sum(-1),
            ],
            -1,
        )

    return np.concatenate(
        [
            z,
            peak,
            y - f,
            describe(marg),
            describe(lift),
            describe(diff),
            (v > e).sum(-1, keepdims=True).astype("f"),
            local_maxsim(v),
        ],
        -1,
    )


def guide_pressure(mixed, calibrated):
    """A fixed linear control calibrated from the same background moments."""
    return mixed + 3 * calibrated[..., 0]


def describe(cheap, calibrated):
    z = guide_pressure(cheap[..., -4], calibrated)
    return np.concatenate([cheap, calibrated, z[..., None]], axis=-1)

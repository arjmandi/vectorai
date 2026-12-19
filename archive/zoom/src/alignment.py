"""Conservative interval fields for comparisons with an unknown sequence.

A source unit is a vertex of the extraction graph. A slot indexes a range
of tokens in a latent summary and has no access to its future content.
"""

import numpy as np

from .native import extension


def ragged(groups):
    sizes = np.fromiter((len(x) for x in groups), int, count=len(groups))
    if not len(sizes) or sizes.min() < 0 or sizes.sum() > 100_000_000:
        raise ValueError("Check sequence lengths")
    ptr = np.r_[0, sizes.cumsum()].astype("i")
    data = np.fromiter((j for a in groups for j in a), dtype="i", count=ptr[-1])
    return data, ptr


def truth(sources, target, grid=32):
    """Labels only. S and T are sequences of hashable tokens, not raw strings."""
    terms = {}
    seq = [[terms.setdefault(x, len(terms)) for x in row] for row in sources]
    y = np.array([terms.get(x, -1) for x in target], "i")
    return extension("alignment").labels(*ragged(seq), y, grid)


def check(h, tolerance=1.0e-9):
    x = np.asarray(h)
    if x.ndim < 2 or x.shape[-2] != x.shape[-1] or not x.size or not np.isfinite(x).all():
        raise ValueError("Expect finite square responses")
    if x.min() < -tolerance or abs(np.tril(x, -1)).max() > tolerance:
        raise ValueError("Nonnegative forward transfers required")
    if np.any(x[..., 1:, :].sum(-1) > x[..., :, :-1].sum(-2) + tolerance):
        raise ValueError("An outgoing transfer exceeds incoming capacity")
    return x


def integrate(h, verify=True):
    """2D prefix integration. Entries below the diagonal have no meaning."""
    x = check(h) if verify else np.asarray(h)
    if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
        raise ValueError("Check response size")
    k = x.shape[-1]
    out = np.zeros((*x.shape[:-2], k + 1, k + 1), "d")
    a = np.cumsum(x, axis=-2, dtype="d")
    out[..., :k, 1:] = np.cumsum(np.triu(a), axis=-1)
    return out


def conservative(entries, advance):
    """entries[j] begins a unit of coverage. advance[i,j] revisits it later.

    Each row of advance is substochastic. Remaining mass stays at that slot.
    """
    t = np.asarray(advance, "d")
    v = np.asarray(entries, "d")
    if (
        v.ndim < 1
        or not v.size
        or t.shape != (*v.shape, v.shape[-1])
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
        or v.min() < 0
        or t.min() < 0
        or np.any(np.tril(t, 0))
        or np.any(t.sum(-1) > 1 + 1.0e-12)
    ):
        raise ValueError("Invalid transfers")
    h = np.zeros_like(t)
    h[..., 0, :] = v
    for i in range(t.shape[-1] - 1):
        flow = h[..., : i + 1, i].sum(-1)
        h[..., i + 1, i + 1 :] = flow[..., None] * t[..., i, i + 1 :]
    return h


def scores(table, indices, ptr, slots=None, upper=False):
    a = np.asarray(table, "d")
    if a.ndim != 3:
        raise ValueError("Check table dimensions")
    k = a.shape[-1] - 1
    if slots is None:
        slots = k
    if type(slots) not in (int, np.int64, np.int32) or slots < 1 or k % slots or k < 1:
        raise ValueError("Grid must divide final resolution")
    return extension("alignment").scores(a, indices, ptr, k // slots, upper and slots != k)


def coarse(h, k):
    """The mass leaving and arriving inside one coarse slot cancels."""
    a = check(h)
    n = a.shape[-1]
    if type(k) is not int or k < 1 or n % k:
        raise ValueError("Grid must divide final resolution")
    u = integrate(a, False)[..., :: n // k, :: n // k]
    diff = np.diff(u[..., :-1, :], axis=-1)
    z = np.diff(diff, axis=-2, prepend=np.zeros_like(diff[..., :1, :]))
    return np.triu(z)


def one_step(value, unit):
    v = np.asarray(value, "d")
    u = np.asarray(unit, "d")
    if v.ndim != 1 or u.shape != (len(v), len(v)):
        raise ValueError("Unmatched cuts")
    return np.max(np.where(np.tri(len(v), dtype=bool).T, v[:, None] + u, -np.inf), axis=0)

"""Learn nonnegative mixtures of alignment paths, with a compressed exact squared loss."""

import numpy as np

from .alignment import check, integrate


def partition(delta, bins=(8, 2, 2)):
    """Group positive fields by where, how broadly and how often words match.

    This partitions the training targets for a dictionary. No stratum label is
    needed to estimate mixture weights on an unlabelled source sentence.
    """
    if len(bins) != 3 or min(bins) < 1:
        raise ValueError("Check partition")
    h = np.asarray(delta)
    if h.ndim != 3 or h.shape[1] != h.shape[2] or np.any(h < 0):
        raise ValueError("Bad shapes")
    good = np.flatnonzero(h[:, 0].sum(1) > 0)
    if len(good) < np.prod(bins):
        raise ValueError("Need more observed matches")
    k = h.shape[-1]
    c = h[:, 0].sum(1, dtype="d")
    prob = h[:, 0] / c.clip(min=1.0e-12)[:, None]
    t = (0.5 + np.arange(k)) / k
    mean = prob @ t
    spread = (prob * (t[None, :] - mean[:, None]) ** 2).sum(1)
    repeated = h.sum((1, 2), dtype="d") / c.clip(min=1.0e-12)
    indices = [good]
    for m, stat in zip(bins, (mean, spread, repeated), strict=True):
        indices = [
            group
            for ix in indices
            for group in np.array_split(ix[np.argsort(stat[ix], kind="stable")], m)
        ]
    basis = []
    for ix in indices:
        # Give each sentence a vote of unit mass, regardless of length.
        avg = (h[ix] / c[ix, None, None]).mean(0)
        basis.append(avg)
    return check(np.stack(basis))


def compress(delta, basis, integrated=True, batch=512):
    """For each row recover p' G p - 2 p' b + c without the original target."""
    h = np.asarray(delta)
    cover = h[:, 0].sum(1, dtype="d")
    if len(h.shape) != 3 or np.shape(basis)[1:] != h.shape[1:] or batch < 1:
        raise ValueError("Check surfaces")

    def flatten(x):
        return (integrate(x, False) if integrated else x).reshape(len(x), -1)

    m = flatten(np.asarray(basis, "d"))
    gram = m @ m.T
    location = np.zeros((len(h), len(m)))
    norm = np.zeros(len(h))
    for j in range(0, len(h), batch):
        sl = slice(j, j + batch)
        y = flatten(check(h[sl]) / cover[sl, None, None].clip(min=1.0e-12))
        location[sl] = y @ m.T
        norm[sl] = (y * y).sum(1)
    return gram, location, norm


def reconstruct(dictionary, weights, total, portable=True):
    """Reconstruct the physical differences or the integrated interval table."""
    a = np.asarray(dictionary, "d")
    w = np.asarray(weights, "d")
    c = np.asarray(total, "d")
    if (
        a.ndim != 3
        or w.ndim != 2
        or a.shape[0] != w.shape[1]
        or c.shape != (len(w),)
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or not np.isfinite(c).all()
        or np.any(c < 0)
        or not np.allclose(w.sum(1), 1.0, atol=1.0e-6, rtol=0.0)
    ):
        raise ValueError("Check coefficients")
    x = integrate(a) if portable else check(a)
    return ((w * c[:, None]) @ x.reshape(len(x), -1)).reshape(len(w), *x.shape[1:])


def reverse_slots(table):
    """Reflect the fitted response in summary position, retaining every total."""
    x = np.asarray(table)
    return np.swapaxes(x[..., ::-1, ::-1], -1, -2)

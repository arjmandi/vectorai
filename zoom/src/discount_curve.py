"""Expected discounted utility from observing a group of new likelihood factors."""

import numpy as np

from .native import extension


def discounts(k):
    if type(k) is not int or not 1 <= k <= 32:
        raise ValueError("Check number of discounts")
    return 1 / np.log2(2 + np.arange(k))


def law(p, full, a, b):
    # The final column of full is the outside hypothesis.
    if (
        full.ndim != 2
        or len(full) == 0
        or full.shape[1] < 2
        or np.any(full < 0)
        or not np.isfinite(full).all()
        or np.max(abs(full.sum(1) - 1)) > 1.0e-11
    ):
        raise ValueError("Check prior")
    vals = []
    for src in (a, b):
        t = np.asarray(src, "d")
        if t.ndim not in [1, 2, 3] or t.shape[-1] == 0:
            raise ValueError("Check outcome table")
        v = np.broadcast_to(t, (*p.shape, t.shape[-1]))
        if not np.isfinite(v).all() or v.min() < 0 or np.max(abs(v.sum(-1) - 1)) > 1e-11:
            raise ValueError("Check conditional law")
        vals.append(v)
    u, v = vals
    if u.shape != v.shape:
        raise ValueError("Check likelihood support")
    return u, v


def expected(full, negative, positive, widths, start=0, k=10):
    """Prefix start was already paid and its observations have updated full."""
    full = np.asarray(full, "d")
    d = np.asarray(widths)
    if (
        full.ndim != 2
        or d.ndim != 1
        or d.dtype.kind not in "iu"
        or not len(d)
        or type(start) is not int
        or start < 0
        or d.min() < start
        or d.max() >= full.shape[1]
    ):
        raise ValueError("Check action profile")
    p = full[:, :-1]
    a, b = law(p, full, negative, positive)
    y = extension("discount_curve").expected(p, a, b, d.astype("i"), start, discounts(k))
    if not np.isfinite(y).all() or y.min() < 0 or y.max() > 1.0 + 2e-10:
        raise ArithmeticError("Invalid expected utility")
    return y


def posterior(full, negative, positive, marks, steps=0):
    """Compare exact and finite Euler updates in homogeneous coordinates."""
    full = np.asarray(full, "d")
    obs = np.asarray(marks)
    if (
        full.ndim != 2
        or obs.ndim != 2
        or len(obs) != len(full)
        or obs.shape[1] >= full.shape[1]
        or obs.dtype.kind not in "iu"
        or type(steps) is not int
        or steps < 0
    ):
        raise ValueError("Check observed prefix")
    a, b = law(full[:, :-1], full, negative, positive)
    n = obs.shape[1]
    if n == 0:
        return full.copy()
    if obs.min() < 0 or obs.max() >= a.shape[-1]:
        raise ValueError("Check observed alphabet")
    u = np.take_along_axis(a[:, :n], obs[:, :, None], axis=-1)[:, :, 0]
    v = np.take_along_axis(b[:, :n], obs[:, :, None], axis=-1)[:, :, 0]
    off = u == 0
    if np.any(off.sum(1) > 1) or np.any(off & (v == 0)):
        raise ValueError("Impossible observation")
    factor = np.ones_like(full)
    factor[:, :n] = np.divide(v, u, where=~off, out=np.ones_like(u))
    # A single singular observation identifies the marked address without an ODE.
    singular = off.any(1)
    factor[singular] = 0.0
    factor[singular, :n] = off[singular]
    if steps:
        with np.errstate(divide="ignore"):
            z = np.log(factor)
            z = np.where(full > 0, z, -np.inf)
            upper = z.max(1, keepdims=True)
            if not np.isfinite(upper).all():
                raise ValueError("Impossible observation")
            z = z - upper
            factor = np.exp(steps * np.log1p(np.maximum(-1, z / steps)))
    a = full * factor
    total = a.sum(1, keepdims=True)
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("Impossible observation")
    return a / total


def net_value(p, k=10):
    v = np.sort(p[:, :-1], axis=1)[:, ::-1][:, :k]
    return v @ discounts(k)[: v.shape[1]]


def compress(a, width):
    x = np.asarray(a, "d")
    if type(width) is not int or width < 1 or not x.ndim or x.shape[-1] % width:
        raise ValueError("Coarsening must divide fine alphabet")
    return x.reshape(*x.shape[:-1], width, -1).sum(-1)

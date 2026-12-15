"""Make room for evidence that cannot help another query.

The model is exact for independent collision indicators across sites, conditional
on the target chain. This is a working surrogate for correlated other topics.
"""

from dataclasses import dataclass

import numpy as np


def checked(p, q):
    a, b = np.broadcast_arrays(np.asarray(p, float), np.asarray(q, float))
    if a.ndim != 2 or not a.size or not np.all((0 <= a) & (a <= b) & (b < 1)):
        raise ValueError("An ordered array of attractive chains is required")
    return a, b


def raw_margins(p, q):
    a, b = checked(p, q)
    m = np.empty_like(a)
    curr = np.zeros(a.shape[1])
    for i, d in enumerate(b - a):
        curr = a[i] + d * curr
        m[i] = curr
    return m


def presence(p):
    return -np.expm1(np.log1p(-p).sum(axis=0))


def no_others(margins, mention, mass):
    """No other topic occupies a location, even when one has probability one."""
    m, s, z = [np.asarray(x, float) for x in (margins, mention, mass)]
    if (
        m.ndim != 2
        or not m.size
        or s.shape != m.shape[1:]
        or z.shape != s.shape
        or not np.all((0 <= s) & (s <= 1))
        or not np.all((0 < z) & (z <= 1))
        or not np.all((0 <= m) & (m <= z + 1e-12))
    ):
        raise ValueError("Check discussion and site probabilities")
    hidden = 1 - s * np.minimum(1.0, m / z)
    free = np.ones_like(hidden)
    if hidden.shape[1] > 1:
        free[:, 1:] *= np.cumprod(hidden[:, :-1], axis=1)
        free[:, :-1] *= np.cumprod(hidden[:, :0:-1], axis=1)[:, ::-1]
    return free


@dataclass
class Tilt:
    p: np.ndarray
    q: np.ndarray
    log_z: np.ndarray
    unique: np.ndarray


def tilt(p, q, free):
    """Tilt the probability of every path by the product of free values at marks."""
    a, b = checked(p, q)
    f = np.asarray(free, float)
    if f.shape != a.shape or not np.all((0 <= f) & (f <= 1)):
        raise ValueError("Missing or invalid site factors")
    start = presence(a)
    if np.any(start == 0):
        raise ValueError("Every topic must allow a nonempty requirement")
    pa, pb = np.empty_like(a), np.empty_like(b)
    log_z = np.zeros_like(start)
    ratio = np.ones_like(start)
    for i in reversed(range(len(a))):
        x = f[i] * ratio
        v, w = a[i] * x, b[i] * x
        u0, u1 = (1 - a[i]) + v, (1 - b[i]) + w
        pa[i] = v / u0
        pb[i] = np.maximum(pa[i], w / u1)
        ratio = np.minimum(1.0, u1 / u0)
        log_z += np.log1p(a[i] * (x - 1))
    # Stable even when essentially the entire tilted mass is the empty path.
    unique = np.exp(log_z) * presence(pa) / start
    if np.any(unique > 1.0 + 1e-10):
        raise ArithmeticError("Tilt gained mass")
    return Tilt(pa, pb, log_z, np.minimum(1.0, unique))


def relative(m, w):
    """Length-normalized expected counts, with zero contribution for impossible marks."""
    total = m.sum(axis=0)
    return m @ np.divide(w, total, out=np.zeros_like(total, float), where=total > 0)


def make_terms(p, q, mention, weight, method):
    """Return one or two sets of rates and two coefficients for any nonnegative bonus."""
    a, b = checked(p, q)
    m = raw_margins(a, b)
    w = np.asarray(weight, float)
    if w.shape != a.shape[1:] or not np.all((w >= 0) & np.isfinite(w)):
        raise ValueError("One nonnegative weight per statement")
    if method == "independent":
        a, b = m, m
    f = no_others(m, mention, presence(a))
    t = tilt(a, b, f)
    bonus = w * t.unique
    if method == "scalar":
        return a, b, w, bonus, t.unique
    if method == "fraction":
        return None, None, relative(m, w), relative(raw_margins(t.p, t.q), bonus), t.unique
    if method not in ("path", "independent"):
        raise ValueError("Unknown reweighting")
    zero = np.zeros_like(w)
    return (
        np.column_stack([a, t.p]),
        np.column_stack([b, t.q]),
        np.r_[w, zero],
        np.r_[zero, bonus],
        t.unique,
    )

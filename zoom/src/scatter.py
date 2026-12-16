"""Variable word lengths induce an expected maximum and an inspection field."""

from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre

from .native import extension

PATIENCE = 1024
ORDER = 5


@lru_cache(maxsize=32)
def gauss(r):
    if not isinstance(r, int) or not 1 <= r <= 32768:
        raise ValueError("Check integration order")
    x, w = roots_legendre(r)
    u, weights = (x + 1.0) / 2.0, w / 2.0
    u.flags.writeable = False
    weights.flags.writeable = False
    return u, weights


def gradient(keep, skip, values, mass, frozen, times):
    if frozen.dtype != bool:
        raise ValueError("Check purchase mask")
    return extension("scatter").settle(
        *[np.ascontiguousarray(x, "d") for x in (keep, skip, values, mass)],
        np.ascontiguousarray(frozen, bool),
        np.ascontiguousarray(times, "d"),
    )


def inputs(words, current, dist, frozen, scale=PATIENCE):
    """Use only the feasible sites. Fixed observations cannot be revealed again."""
    if (
        words.ndim != 2
        or words.shape != current.shape
        or words.shape != dist.mean.shape
        or words.shape != frozen.shape
        or frozen.dtype != bool
        or not np.isfinite(words).all()
        or words.min() <= 0
        or not (scale > 0 and np.isfinite(scale))
        or not np.isfinite(current).all()
        or (current < 0).any()
        or not np.array_equal(dist.mean[~frozen], current[~frozen])
    ):
        raise ValueError("Check contingent values")
    c = np.minimum(words / scale, 1.0)
    q = np.where(words <= scale, -np.expm1(-c), 0.0)
    price = np.expm1(c)
    return (q, current / price, dist.paid / price[:, :, None], dist.rho, frozen)


def prices(words, current, dist, frozen, order=ORDER):
    """Zero denotes the marginal effect of buying just one additional observation."""
    args = inputs(words, current, dist, frozen)
    x, w = gauss(order) if order else (np.zeros(1), np.ones(1))
    _, g = gradient(*args, x)
    result = np.einsum("ntm,t->nm", g, w)
    if not np.isfinite(result).all() or (result < -1e-10).any() or np.any(result[frozen]):
        raise ArithmeticError("Invalid expected exposure price")
    return np.maximum(result, 0.0)


def solo(dist, words):
    """Largest expected gain conditional on a single threshold in each coordinate."""
    diff = np.maximum(0, dist.paid - dist.mean[:, :, None])
    return np.exp(-words / PATIENCE) * np.einsum("ijk,ijk->ij", diff, dist.rho)

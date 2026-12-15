"""KL uncertainty and simultaneous decision radii for a progressively specified response field."""

import numpy as np
from scipy.special import logsumexp

from .facets import _positive, _unit, solve


def boxes(lo, hi, p, prior, importance, temp):
    """Tight componentwise intervals on the centered, scaled gradient at p."""
    left = _positive(lo, 2)
    right = _positive(hi, 2)
    p, r, w = _unit(p), _unit(prior), _unit(importance)
    if (
        left.shape != right.shape
        or left.shape != (len(p), len(w))
        or p.shape != r.shape
        or np.any(left > right)
        or not 0 < temp < np.inf
    ):
        raise ValueError("Check bounds, prior and temperature")
    diff = (right - left) * p[:, None]
    low = (left / (p @ right - diff)) @ w
    high = (right / (p @ left + diff)) @ w
    ratio = np.log(p) - np.log(r)
    center = ratio - p @ ratio
    return (low - 1) / temp - center, (high - 1) / temp - center


def chord(a, b, p):
    """Maximum of the chord relaxation on the box intersected with mean zero."""
    scale = np.maximum(0, b.max())
    start = np.exp(a - scale)
    change = np.exp(b - scale) - start
    width = b - a
    budget = max(0.0, -float(p @ a))
    fixed = float(p @ start)
    if not width.any() or budget == 0:
        return max(0.0, float(logsumexp(a, b=p)))
    slope = np.divide(change, width, out=np.zeros_like(width), where=width > 0)
    idx = np.argsort(-slope)
    price = (p * width)[idx]
    used = np.minimum(price, np.maximum(0, budget - np.r_[0.0, np.cumsum(price)[:-1]]))
    return max(0.0, float(scale + np.log(fixed + slope[idx] @ used)))


def bound(lo, hi, p, prior, importance, temp):
    a, b = boxes(lo, hi, p, prior, importance, temp)
    p = _unit(p)
    # Pad the interval against small round-off. This is a numerical guard, not interval arithmetic.
    a = a - 2e-12
    b = np.maximum(a, b + 2e-12)
    return chord(a, b, p)


def preview(k, bits, floor=0.029):
    """Return one dyadic cell per entry. Releasing another bit can only narrow it."""
    k = _positive(k, 2)
    if (
        k.max() > 1
        or not 0 < floor <= k.min()
        or not isinstance(bits, (int, np.integer))
        or not 0 <= bits <= 30
    ):
        raise ValueError("Invalid response or precision")
    scale = 2**bits
    left = np.minimum(np.floor(k * scale), scale - 1)
    return np.maximum(left / scale, floor), (left + 1) / scale


def approximate(lo, hi, prior, importance, temp, **kwargs):
    left, right = np.asarray(lo, float), np.asarray(hi, float)
    sol = solve((left + right) * 0.5, prior, importance, temp=temp, **kwargs)
    return sol.p, bound(left, right, sol.p, prior, importance, temp)

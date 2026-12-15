"""Pre-observation probability of recovering a whole unordered explanation."""

import numpy as np

from .native import extension


def expected(
    logits, negative, positive, cost, widths, small=8, large=32, scale=1024.0, priced=True
):
    """Output axes are question, depth, criterion, cardinality (one to four).

    An address outside the prefix is never checked. Conditional on the set of
    marks, observations at the paid addresses are independent. Criteria are
    the two address limits, and independent exponential word patience.
    """
    s = np.asarray(logits, "d")
    a, b = np.asarray(negative, "d"), np.asarray(positive, "d")
    w = np.asarray(cost, "d")
    d = np.asarray(widths)
    if (
        s.ndim != 2
        or not s.size
        or not np.isfinite(s).all()
        or d.ndim != 1
        or not d.size
        or d.dtype.kind not in "iu"
        or a.ndim != 3
        or a.shape != b.shape
        or a.shape[0] != len(s)
        or w.shape != s.shape
        or d.min() < 0
        or d.max() > a.shape[1]
        or a.shape[1] > s.shape[1]
        or not a.shape[2]
        or min(a.min(initial=1.0), b.min(initial=1.0)) <= 0
        or not np.isfinite(a + b).all()
        or not np.isfinite(w).all()
        or w.min() <= 0
        or not 1 <= small <= large <= s.shape[1]
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Check prior, costs, possible outcomes, widths and ranking targets")
    z = s - s.max(1, keepdims=True)
    if z.min() < -40:
        raise ValueError("Use a bounded prior or rescale explicitly")
    if max(abs(x.sum(-1) - 1.0).max(initial=0.0) for x in (a, b)) > 1.0e-11:
        raise ValueError("Unnormalized probabilities")
    p = extension("offer_sets").sweep(z, a, b, w, d.astype("i"), small, large, scale, priced)
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0 + 1.0e-9:
        raise ArithmeticError("Invalid probability")
    return p


def compress(t, size):
    """Coarsen by consecutive bins. This preserves the fitted joint law exactly."""
    u = np.asarray(t, "d")
    if not u.ndim or type(size) is not int or size < 1 or not u.shape[-1] or u.shape[-1] % size:
        raise ValueError("Require a divisor of the fine alphabet size")
    return u.reshape(*u.shape[:-1], size, -1).sum(-1)


def likelihood(prior, a, b, observed, widths):
    """Posterior log strengths after revealing the requested number of replies."""
    v = np.asarray(observed)
    z = np.array(prior, dtype="d", copy=True)
    d = np.asarray(widths)
    if (
        a.shape != b.shape
        or a.ndim != 3
        or v.shape != a.shape[:2]
        or v.dtype.kind not in "iu"
        or d.dtype.kind not in "iu"
        or d.shape != (len(z),)
        or d.min() < 0
        or d.max() > v.shape[1]
        or z.ndim != 2
        or len(z) != len(v)
        or z.shape[1] < v.shape[1]
        or not np.isfinite(z).all()
    ):
        raise ValueError("Check paid outcomes")
    i, j = np.nonzero(np.arange(v.shape[1]) < d[:, None])
    k = v[i, j]
    if (
        np.any(k < 0)
        or np.any(k >= a.shape[-1])
        or np.any(a[i, j, k] <= 0)
        or np.any(b[i, j, k] <= 0)
    ):
        raise ValueError("Invalid response category")
    z[i, j] += np.log(b[i, j, k]) - np.log(a[i, j, k])
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite update")
    return z

"""Independent finite solutions for the role assignment field.

All returned series are length 16 in bit-mask order.  Coefficient m has
degree popcount(m). Calculations here are independent of the serving kernel.
"""

import itertools
import math

import numpy as np

R = 4
WIDTH = 1 << R
POW = np.array([i.bit_count() for i in range(WIDTH)])
SLOTS = tuple(tuple(r for r in range(R) if i >> r & 1) for i in range(WIDTH))
TERMS = tuple(tuple((i ^ j, j) for j in range(1, i + 1) if i & j == j) for i in range(WIDTH))


def validate(x):
    a = np.asarray(x, float)
    if a.ndim != 2 or a.shape[1] != R or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Check assignment weights")
    return a


def weights(s, signals, temperature, beta, shift=None):
    if (
        s.ndim not in (1, 2)
        or not s.size
        or signals.shape != s.shape + (R,)
        or not np.isfinite(s).all()
        or not np.isfinite(signals).all()
        or not (0.1 <= temperature <= 10)
        or not (0 <= beta <= 10)
    ):
        raise ValueError("Invalid affinity parameters")
    logits = s.astype(float)
    log_mass = (logits - logits.max(axis=-1, keepdims=True)) / temperature
    pattern = signals.astype(float)
    if shift is not None:
        if (
            shift.shape != s.shape
            or shift.dtype.kind not in "ui"
            or np.any((shift < 0) | (shift >= R))
        ):
            raise ValueError("Check row alignment")
        select = (np.arange(R) - shift.astype(np.int64)[..., None]) % R
        pattern = np.take_along_axis(pattern, select, axis=-1)
    diff = beta * (pattern - pattern.max(axis=-1, keepdims=True))
    if np.min(log_mass + diff.min(-1)) < -130:
        raise ValueError("Rescale to avoid underflow")
    role = np.exp(diff)
    return R * np.exp(log_mass[..., None]) * role / role.sum(axis=-1, keepdims=True)


def signature(x):
    """The 15 coefficients of the polynomial log P. Products may be accumulated online."""
    a = validate(x)
    c = np.zeros(WIDTH)
    for i, cols in enumerate(SLOTS[1:], 1):
        k = len(cols)
        c[i] = (-1) ** (k - 1) * math.factorial(k - 1) * math.fsum(a[:, cols].prod(1))
    return c


def integrate(c):
    """Solve P'=F P by matching each occupied degree in increasing order."""
    if c.shape != (WIDTH,) or c[0] or not np.isfinite(c).all():
        raise ValueError("Check log-field signature")
    a = np.zeros(WIDTH)
    a[0] = 1.0
    for i in range(1, WIDTH):
        a[i] = math.fsum(POW[j] * c[j] * a[k] for k, j in TERMS[i]) / POW[i]
    return a


def field(t, state, c):
    if state.shape != (WIDTH,) or c.shape != (WIDTH,) or not math.isfinite(t) or t < 0:
        raise ValueError("Invalid field arguments")
    g = np.zeros(WIDTH)
    g[1:] = POW[1:] * np.power(t, POW[1:] - 1) * c[1:]
    return np.array([math.fsum(state[k] * g[j] for k, j in pairs) for pairs in TERMS])


def step(a, row):
    """Append one candidate. Every term using it twice is excluded."""
    q = a.copy()
    for i in range(1, WIDTH):
        q[i] += math.fsum(row[r] * a[i ^ (1 << r)] for r in SLOTS[i])
    return q


def product(x):
    a = np.zeros(WIDTH)
    a[0] = 1.0
    for w in validate(x):
        a = step(a, w)
    return a


def explicit(x):
    a = validate(x)
    if len(a) > 12:
        raise ValueError("Explicit enumeration is only for small cases")
    return np.array(
        [
            math.fsum(
                math.prod(a[i, r] for i, r in zip(assigned, slots, strict=True))
                for assigned in itertools.permutations(range(len(a)), len(slots))
            )
            for slots in SLOTS
        ]
    )


def degree(a):
    if a.shape != (WIDTH,):
        raise ValueError("Check coefficient layout")
    return np.bincount(POW, weights=a, minlength=R + 1)


def total(x):
    return degree(product(x))


def marginals(x):
    """Deliberately expensive direct deletion check for small instances."""
    a = validate(x)
    if len(a) > 24 or len(a) < R or not np.all(a > 0):
        raise ValueError("Use small positive examples")
    z = total(a)
    out = np.empty((len(a), R + 1))
    for j in range(len(a)):
        out[j] = 1.0 - total(np.delete(a, j, 0)) / z
    return out


def mixture(histogram):
    h = np.asarray(histogram, float)
    if (
        h.shape != (R + 1, R + 1)
        or not np.isfinite(h).all()
        or np.min(h) < 0
        or h[0].sum()
        or np.any(np.triu(h, 1))
        or not 1e-8 < h.sum() < 1e15
    ):
        raise ValueError("Check mass on total and surviving sizes")
    h = h / h.sum()
    return h.diagonal().copy(), np.sum(h[1:] / np.arange(1, R + 1)[:, None], axis=0)


def objective(x, selection, hist):
    a = validate(x)
    if selection.shape != (len(a),) or selection.dtype != np.bool_:
        raise ValueError("Invalid displayed set")
    full, credit = mixture(hist)
    complete = float(full @ (total(a[selection]) / total(a)))
    covered = float(marginals(a)[selection].sum(0) @ credit)
    return complete, covered


def brute(x, selection, hist):
    """Enumerate visible sets explicitly rather than differentiating the product."""
    a = validate(x)
    complete = covered = 0.0
    full, credit = mixture(hist)
    for k in range(1, R + 1):
        sets = list(itertools.combinations(range(len(a)), k))
        z = np.array([degree(explicit(a[list(s)]))[k] for s in sets])
        p = z / z.sum()
        count = np.array([selection[list(s)].sum() for s in sets])
        complete += full[k] * (p @ (count == k))
        covered += credit[k] * (p @ count)
    return complete, covered

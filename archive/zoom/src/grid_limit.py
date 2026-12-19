"""Certified spatial interpolation envelopes with independent RK4 stage errors."""

import numpy as np

from .response_audit import BINS, CAP, check

STAGE = 2.0**-34
STATE = 2.0**-36
FLOAT = 2.0**-18
WIDTH = 1 / 128
COARSE = tuple(range(2, 257))
PROBE = (257, 258, 261, 500, 512, 513, 777, 1024, 2049, 4097, 65537)
KINDS = ("draw", "grid")


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def point(x):
    return x, x


def plus(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def scale(a, f):
    check(f > 0)
    return down(a[0] * f), up(a[1] * f)


def times(a, b):
    c = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return down(np.minimum.reduce(c)), up(np.maximum.reduce(c))


def ratio(a, b):
    check((b[0] > 0).all())
    return times(a, (down(1 / b[1]), up(1 / b[0])))


def clip(a, lower=0):
    return np.clip(a[0], lower, 1.0), np.clip(a[1], lower, 1.0)


def validate(a):
    x, y = a
    check(x.shape == y.shape and x.dtype == y.dtype == np.float64)
    check(np.isfinite(x).all() and np.isfinite(y).all() and (x <= y).all())


def polynomial():
    """Exact integer power coefficients for T0 to T8, lowest exponent first."""
    t = np.zeros((9, 9), dtype=np.int64)
    t[0, 0] = t[1, 1] = 1
    for j in range(2, len(t)):
        t[j, 1:] = 2 * t[j - 1, :-1]
        t[j] -= t[j - 2]
    return t


def power(c):
    # All constants are small integers, all products and sums are enclosed.
    p = polynomial()
    out = []
    for j in range(9):
        val = point(np.zeros(len(c)))
        for k in range(9):
            if p[k, j]:
                val = plus(val, times(point(c[:, k]), point(float(p[k, j]))))
        out.append(val)
    return tuple(reversed(out))


def bounds(c):
    check(c.dtype == np.float64 and c.ndim == 2 and c.shape[1] == 9 and np.isfinite(c).all())
    norm = lipschitz = tail = np.zeros(len(c))
    for j in range(c.shape[1]):
        t = abs(c[:, j])
        norm = up(norm + t)
        lipschitz = up(lipschitz + up(t * j**2))
        if j > 2:
            tail = up(tail + up(t * (j * j * (j * j - 1) // 3)))
    check((lipschitz <= 10).all(), "The monotone RK step bound does not apply")
    lo = down(4 * c[:, 2] - tail)
    hi = up(4 * c[:, 2] + tail)
    perturb = up(up(FLOAT * norm) + STAGE)
    err = plus(scale((np.minimum(0.0, lo), np.maximum(0.0, hi)), WIDTH**2 / 8), (-perturb, perturb))
    validate(err)
    return err, dict(lipschitz=lipschitz, second_lo=lo, second_hi=hi, guard=perturb)


def step(p, err, x):
    def f(state):
        y = clip(state, -1)
        v = p[0]
        for a in p[1:]:
            v = plus(times(v, y), a)
        return plus(v, err)

    initial = point(x)
    k1 = f(initial)
    k2 = f(plus(initial, scale(k1, 1 / 32)))
    k3 = f(plus(initial, scale(k2, 1 / 32)))
    k4 = f(plus(initial, scale(k3, 1 / 16)))
    weighted = plus(plus(k1, k4), scale(plus(k2, k3), 2.0))
    end = plus(initial, times(weighted, (down(1 / 96), up(1 / 96))))
    return clip(plus(end, (-STATE, STATE)))


def mass(z):
    x = ratio((down(1.0 - z), up(1.0 - z)), (down(1.0 + z), up(1.0 + z)))
    sq = times(x, x)
    return clip(plus(times(sq, sq), (-STATE, STATE)))


def envelope(c):
    err, stats = bounds(c)
    p = power(c)
    left = right = np.zeros(len(c))
    for _ in range(16):
        left, right = step(p, err, left)[0], step(p, err, right)[1]
        validate((left, right))
    interval = (mass(right)[0], mass(left)[1])
    validate(interval)
    check(interval[0][0] > 0)
    return interval, dict(**stats, perturb_lo=err[0], perturb_hi=err[1], low=left, high=right)


def limiting(c):
    """Compute RK4 with exact polynomial access at every stage, in binary64."""

    def f(z):
        return np.polynomial.chebyshev.chebval(np.clip(z, -1.0, 1.0), c.T, tensor=False)

    x = np.zeros(len(c))
    for _ in range(16):
        k = f(x)
        l2 = f(x + k / 32)
        m = f(x + l2 / 32)
        t = f(x + m / 16)
        x = np.clip(x + (k + 2 * l2 + 2 * m + t) / 96, 0, 1)
    return ((1 - x) / (1 + x)) ** 4


def analytic():
    result = np.zeros((BINS, 9))
    result[:, 0] = np.linspace(0, CAP, BINS) / 16
    result[:, 2] = -result[:, 0]
    return result


def enclosed(a, x):
    validate(a)
    check(a[0].shape == x.shape and np.isfinite(x).all())
    left = x - a[0]
    right = a[1] - x
    check(
        (left >= 0).all() and (right >= 0).all(),
        "Out of bounds",
        float(left.min()),
        float(right.min()),
    )
    return dict(min_left=left.min(), min_right=right.min())

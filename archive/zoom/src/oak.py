"""Choose word depths and measure the entire cost curve with integer accounting."""

import numpy as np

from .native import extension
from .rowan import check

SCALE = 100_000_000


def kernel():
    return extension("oak")


def general():
    return extension("oak_more")


def integral(data):
    a = np.asarray(data)
    check(
        a.ndim == 2
        and a.dtype.kind in "iu"
        and 0 < a.size <= 50_000_000
        and 1 <= a.shape[1] <= 16
        and a.min() >= -1_000_000_000
        and a.max() <= 1_000_000_000
    )
    return np.ascontiguousarray(a, dtype="i")


def quantize(gains):
    """Integer scores. The sum of the two rounding errors is at most 1/SCALE per word."""
    a = np.asarray(gains, float)
    check(
        a.ndim == 2
        and a.shape[1] == 2
        and a.size > 0
        and np.isfinite(a).all()
        and (np.abs(a) <= 10).all()
    )
    return np.rint(a * SCALE).astype("i")


def allocations(data, ptr, cost, nested=False):
    a = integral(data)
    t, k = np.asarray(ptr), np.asarray(cost)
    check(
        t.ndim == k.ndim == 1
        and t.dtype.kind in "iu"
        and k.dtype.kind in "iu"
        and len(t) == len(k) + 1
        and len(k) > 0
        and t[0] == 0
        and t[-1] == len(a)
        and (t[1:] >= t[:-1]).all()
        and k.min() >= 0
        and k.max() <= 2 * len(a)
    )
    result = kernel().batch(a, np.ascontiguousarray(t, "i"), np.ascontiguousarray(k, "i"), nested)
    check(
        result.shape == (len(a),)
        and np.isin(result, [0, 1, 2]).all()
        and np.array_equal(np.diff(np.r_[0, np.cumsum(result, dtype=np.int64)][t]), k)
    )
    return result


def direct(data):
    """Independent row-at-a-time recurrence for small curves."""
    y = np.zeros(1, dtype=np.int64)
    for row in integral(data):
        z = np.full(len(y) + len(row), -(10**18), dtype="i8")
        for d, u in enumerate(np.r_[0, np.cumsum(row, dtype=np.int64)]):
            z[d : d + len(y)] = np.maximum(z[d : d + len(y)], y + u)
        y = z
    return y


def check_policy(data, values):
    a = integral(data)
    k = np.arange(2 * len(a) + 1)
    ptr = np.arange(len(k) + 1) * len(a)
    for nested, curve in enumerate(values[:2]):
        d = allocations(np.tile(a, (len(k), 1)), ptr, k, bool(nested)).reshape(len(k), len(a))
        if nested:
            check((np.diff(d, axis=0) >= 0).all())
        v = np.where(d > 0, a[:, 0], 0).astype("i8") + np.where(d == 2, a[:, 1], 0)
        check(np.array_equal(v.sum(1), curve))


def agreement(data, recover=True):
    a = integral(data)
    y = direct(a)
    z = kernel().reference(a)
    v = general().values(a)
    check(np.array_equal(y, z) and np.array_equal(y, v))
    if a.shape[1] == 2:
        parts = kernel().gaps(a)
        exact, greedy, twice = parts
        gap = twice - 2 * greedy
        loss = exact - greedy
        check(
            np.array_equal(exact, y)
            and np.array_equal(kernel().values(a), y)
            and (loss >= 0).all()
            and (twice >= 2 * exact).all()
            and (np.diff(twice, 2) <= 0).all()
            and gap.max() <= max(0, int(np.max(a[:, 1].astype("i8") - a[:, 0])))
        )
        if recover:
            check_policy(a, parts)
    return len(y)

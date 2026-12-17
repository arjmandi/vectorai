"""Exact endpoint coupling and bounded quantile resolution for specified widths."""

from collections import Counter
from dataclasses import dataclass
from operator import index

import numpy as np

from .guten import WIDTHS, check


@dataclass(frozen=True)
class Profile:
    spans: np.ndarray
    amount: np.ndarray
    total: int
    # Uniform absolute bound in probability units before any later rounding.
    bound: float

    def emit(self, base, weight, n):
        base, weight = np.asarray(base), np.asarray(weight, dtype="d")
        check(base.ndim == 1 and base.dtype.kind in "iu" and base.shape == weight.shape and n > 0)
        check(np.isfinite(weight).all() and (weight >= 0).all())
        s = (base.astype("i8")[:, None, None] + self.spans[None]).reshape(-1, 2)
        v = (weight[:, None] * (self.amount / self.total)).reshape(-1)
        keep = (s[:, 0] >= 0) & (s[:, 1] <= n) & (v > 0)
        return s[keep], v[keep]


def _couple(a, b):
    # Both lists have the same total. This uses integer arithmetic even for large counts.
    left = iter(sorted(a.items()))
    right = iter(sorted(b.items()))
    x, i = next(left)
    y, j = next(right)
    while True:
        t = min(i, j)
        yield x, y, t
        i -= t
        j -= t
        if not i:
            if (v := next(left, None)) is None:
                check(not j and next(right, None) is None)
                break
            x, i = v
        if not j:
            y, j = next(right)


def _midpoints(a, k):
    total = sum(a.values())
    top = 0
    hits = 0
    out = {}
    worst = 0
    for x, mass in sorted(a.items()):
        top += mass
        # (2i+1)*total <= 2*k*top for i in [0,k).
        count = (2 * k * top + total) // (2 * total)
        if count > hits:
            out[x] = (count - hits) * total
        worst = max(worst, abs(total * count - k * top))
        hits = count
    check(hits == k and 2 * worst <= total)
    return out, worst


def profile(spans, counts=None, widths=WIDTHS, k=None, method="rebuild"):
    """Build raw, marginally equivalent or quantile records. Coordinates may be signed."""
    s = np.asarray(spans)
    check(s.ndim == 2 and s.shape[1] == 2 and len(s) > 0 and s.dtype.kind in "iu")
    w = list(map(index, widths))
    check(w and w[0] > 0 and w == sorted(set(w)) and w[-1] < 2**31)
    check(method in ("rebuild", "raw", "compact") and (k is None or method == "compact"))
    scale = index(k) if k is not None else 1
    check((1 <= scale <= 2**20) and (method != "compact" or k is not None))
    c = [1] * len(s) if counts is None else list(map(index, counts))
    check(len(c) == len(s) and min(c) >= 0 and 0 < sum(c) * scale <= 2**60)
    original = Counter()
    for (x, y), value in zip(s.tolist(), c, strict=True):
        check(-(2**31) <= x < y < 2**31)
        if value and y - x <= w[-1]:
            original[x, y] += value
    result = Counter()
    error = 0
    previous = 0
    for width in w:
        use = {(x, y): v for (x, y), v in original.items() if previous < y - x <= width}
        if use:
            left, right = Counter(), Counter()
            for (x, y), v in use.items():
                left[x] += v
                right[y] += v
            if method == "compact":
                left, el = _midpoints(left, scale)
                right, er = _midpoints(right, scale)
            else:
                el = er = 0
            pairs = {(x, y): t for x, y, t in _couple(left, right)}
            check(sum(pairs.values()) == sum(use.values()) * scale)
            check(all(previous < y - x <= width for x, y in pairs))
            if method == "raw" or (method == "rebuild" and len(use) <= len(pairs)):
                result.update(use)
            else:
                result.update(pairs)
                error += el + er
        previous = width
    keys = sorted(result)
    total = sum(c) * scale
    check(sum(result.values()) <= total and error * scale <= total)
    return Profile(
        np.array(keys, "i4").reshape(-1, 2),
        np.array([result[k] for k in keys], "i8"),
        total,
        error / total,
    )


def credit(p, x, width):
    """Integer containment credit before shifting and clipping to a book."""
    a, b = p.spans.T
    where = np.asarray(x)
    return ((where[..., None] <= a) & (b <= where[..., None] + width)) @ p.amount

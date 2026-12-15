"""Last-winner calibration and exact grouping of the inspections of a live rule."""

import math
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappush, heapreplace

import numpy as np

CUTS = (3, 8, 32)
RULES = ("factor", "margin", "once", "no_shift", "live")
LEVELS = (0.01, 0.05, 0.10)


def quantile(values, alpha):
    if values.ndim != 1 or not len(values) or np.any(np.isnan(values)) or not 0 < alpha < 1:
        raise ValueError("Check calibration")
    rank = math.ceil((len(values) + 1) * (1 - Fraction(str(alpha))))
    return float(np.partition(values, rank - 1)[rank - 1]) if rank <= len(values) else np.inf


def statistic(boundary, cheap, shift, scale):
    return ((float(boundary) - float(cheap)) - shift) / scale


def serial(b, values, k, t, shift, scale):
    """Read only up to the stopping depth. The heap is a separate implementation."""
    best = []
    for j in range(len(b)):
        score = float(values[j])
        if j < k:
            heappush(best, score)
        elif best[0] < score:
            heapreplace(best, score)
        if j + 1 >= k and (j + 1 == len(b) or statistic(best[0], b[j + 1], shift, scale) > t):
            return j + 1
    raise ValueError("Invalid stop")


def next_group(b, top, m, k, t, shift, scale):
    """Minimum further inspections over every possible completion of the known prefix."""
    # top is sorted by decreasing score and includes at least k items.
    if m == len(b) or statistic(top[k - 1], b[m], shift, scale) > t:
        return 0
    q = min(k, len(b) - m)
    # The first possible stop is a monotone test in the number j of new scores.
    lo, hi = 1, q
    while lo < hi:
        j = (lo + hi) // 2
        if statistic(top[k - j - 1], b[m + j], shift, scale) > t:
            hi = j
        else:
            lo = j + 1
    return lo


def together(b, read, k, t, shift, scale):
    """Read exactly as far as serial, grouping only mathematically mandatory calls."""
    top = np.sort(read(0, k))[::-1]
    m = k
    calls = 1
    while m < len(b):
        batch = next_group(b, top, m, k, t, shift, scale)
        if batch == 0:
            break
        top = np.sort(np.concatenate((top, read(m, m + batch))))[::-1][:k]
        m += batch
        calls += 1
    return m, calls


def one_jump(b, k, boundary, t, shift, scale):
    """A fixed threshold on sorted scores. No approximation in the stopping comparison."""
    lo, hi = k, len(b)
    while lo < hi:
        m = (lo + hi) // 2
        if statistic(boundary, b[m], shift, scale) > t:
            hi = m
        else:
            lo = m + 1
    return lo


def proportional(n, k, t):
    # Compare ratios themselves. Rounding t*k can cross an integer.
    lo, hi = k, n
    while lo < hi:
        m = (lo + hi + 1) // 2
        if m / k <= t:
            lo = m
        else:
            hi = m - 1
    return lo


def extend(early, later):
    keep = set(early)
    if len(early) > len(later) or len(keep) != len(early):
        raise ValueError("Invalid prefix")
    return (tuple(early) + tuple(i for i in later if i not in keep))[: len(later)]


@dataclass
class Walk:
    depth: int
    calls: int
    order: tuple


class Route:
    """An evaluation trace. The true answer is used for calibration and auditing only."""

    def __init__(self, cheap, fine):
        if (
            cheap.ndim != 1
            or fine.shape != cheap.shape
            or len(cheap) < max(CUTS)
            or not np.isfinite(cheap).all()
            or not np.isfinite(fine).all()
            or np.max(np.abs(cheap)) > 1e6
            or np.max(np.abs(fine)) > 1e6
        ):
            raise ValueError("Invalid ranking")
        self.n = len(cheap)
        self.order = np.argsort(-cheap, kind="stable")
        self.b = cheap[self.order].astype(float)
        self.f = fine[self.order].astype(float)
        self.scale = max(float(np.std(self.b)), 1e-12)
        self.shift = float(np.median(self.f[:3] - self.b[:3]))
        self.inverse = np.empty(self.n, "i")
        self.inverse[self.order] = np.arange(self.n)
        winners = np.argsort(-fine, kind="stable")[: max(CUTS)]
        self.true = tuple(winners)
        self.last = {k: int(self.inverse[winners[:k]].max() + 1) for k in CUTS}

    def critical(self, k, rule):
        if rule not in RULES:
            raise ValueError("Unknown stopping rule")
        r = self.last[k]
        if rule == "factor":
            return r / k
        if r == k:
            return -np.inf
        if rule == "margin":
            return statistic(self.b[k - 1], self.b[r - 1], 0, self.scale)
        if rule == "once":
            level = self.f[:k].min()
        else:
            level = np.partition(self.f[: r - 1], -k)[-k]
        return statistic(level, self.b[r - 1], 0 if rule == "no_shift" else self.shift, self.scale)

    def needs(self):
        return np.array([[self.critical(k, mode) for k in CUTS] for mode in RULES])

    def walk(self, k, rule, t, verify=True):
        if k not in CUTS or rule not in RULES or math.isnan(t):
            raise ValueError("Check cut, price and rule")
        if rule == "factor":
            m = proportional(self.n, k, t)
            calls = 1
        elif rule == "margin":
            m = one_jump(self.b, k, self.b[k - 1], t, 0, self.scale)
            calls = 1
        elif rule == "once":
            m = one_jump(self.b, k, self.f[:k].min(), t, self.shift, self.scale)
            calls = 1 + int(m > k)
        else:
            delta = self.shift if rule == "live" else 0
            m, calls = together(self.b, lambda a, b: self.f[a:b], k, t, delta, self.scale)
            if verify:
                check = serial(self.b, self.f, k, t, delta, self.scale)
                if check != m:
                    raise ArithmeticError("Grouping changed a stop")
        inside = np.lexsort((self.order[:m], -self.f[:m]))[:k]
        order = tuple(self.order[inside])
        if verify and ((order == self.true[:k]) != (m >= self.last[k])):
            raise ArithmeticError("Incorrect fine ordering")
        return Walk(m, calls, order)


def cheapest(depths, successes, k, limits=None):
    """Lower convex envelope for query-independent mixtures, evaluated at an exact count."""
    n = len(depths)
    if (
        not n
        or not isinstance(successes, (int, np.integer))
        or not 0 <= successes <= n
        or k < 1
        or depths.ndim != 1
        or depths.dtype.kind not in "iu"
        or depths.min() < k
    ):
        raise ValueError("Check fixed depths")
    if limits is None:
        limits = np.full(n, depths.max(), np.int64)
    if limits.shape != depths.shape or limits.dtype.kind not in "iu" or np.any(limits < depths):
        raise ValueError("Incorrect title size")
    # Use integer total work, since a depth above the size of one book costs
    # only the full scan there. The success count stays constant between events.
    levels, counts = np.unique(depths, return_counts=True)

    def total(y):
        return int(np.minimum(y, limits).sum())

    points = [
        (int(x), total(int(y)), int(y)) for x, y in zip(np.cumsum(counts), levels, strict=True)
    ]
    if points[0][2] > k:
        points.insert(0, (0, n * k, k))
    fixed = next(w for w in points if w[0] >= successes)
    if successes <= points[0][0]:
        return fixed[2], fixed[1] / n, float(k), k, k, 0.0
    hull = []
    for p in points:
        while len(hull) >= 2:
            a, b = hull[-2:]
            # Remove b if the chord to p costs no more at the same coverage.
            if (b[1] - a[1]) * (p[0] - b[0]) < (p[1] - b[1]) * (b[0] - a[0]):
                break
            hull.pop()
        hull.append(p)
    for a, b in zip(hull[:-1], hull[1:], strict=True):
        if a[0] <= successes <= b[0]:
            f = Fraction(int(successes) - a[0], b[0] - a[0])
            return (
                fixed[2],
                fixed[1] / n,
                float((a[1] + f * (b[1] - a[1])) / n),
                a[2],
                b[2],
                float(f),
            )
    raise ArithmeticError("Coverage outside envelope")

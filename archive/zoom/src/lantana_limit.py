"""Exact feasibility and maximum number of satisfied groups for three answer biases."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush

import numpy as np


def check(ok, *why):
    if not ok:
        raise ValueError(why or ("Invalid threshold certificate",))


def integers(score):
    check(score.ndim == 2 and score.shape[1] == 3 and np.isfinite(score).all())
    q = [float(x).as_integer_ratio() for x in score.ravel()]
    d = max(y for _, y in q)
    check(all(d % y == 0 for _, y in q))
    units = 3 * d
    x = [a * (units // y) for a, y in q]
    rows = list(zip(x[::3], x[1::3], x[2::3], strict=True))
    cap = 2 * max(max(v) - min(v) for v in rows) + 3
    return units, cap, rows


def classify(rows, u, v):
    return np.array(
        [int(np.argmax(np.array([a, b + u, c + v], dtype=object))) for a, b, c in rows], dtype="i"
    )


def interval(rows, truth, indices, cap):
    # Lower then upper endpoint on u, v and d=v-u.
    left, r, m, s, n, t = -cap, cap, -cap, cap, -cap, cap
    for i in indices:
        a, b, c = rows[i]
        y = truth[i]
        if y == -1:
            return (1, 0, 1, 0, 1, 0)
        if y == 0:
            r = min(r, a - b)
            s = min(s, a - c)
        elif y == 1:
            left = max(left, a - b + 1)
            t = min(t, b - c)
        else:
            check(y == 2)
            m = max(m, a - c + 1)
            n = max(n, b - c + 1)
    return (left, r, m, s, n, t)


def narrow(box):
    a, b, c, d, e, f = box
    if a > b or c > d or e > f or a + e > d or b + f < c:
        return None
    return (
        max(a, c - f),
        min(b, d - e),
        max(c, a + e),
        min(d, b + f),
        max(e, c - b),
        min(f, d - a),
    )


def covers(box, u, v):
    a, b, c, d, e, f = box
    return a <= u <= b and c <= v <= d and e <= v - u <= f


class Axis:
    """Masks for intervals intersecting a slab, in log time plus bit operations."""

    def __init__(self, intervals):
        starts, stops = zip(*intervals, strict=True)
        self.lo = sorted(starts)
        self.hi = sorted(stops)
        self.events = sorted(set(starts) | {x + 1 for x in stops})
        self.left = [0]
        for j in sorted(range(len(starts)), key=starts.__getitem__):
            self.left.append(self.left[-1] | (1 << j))
        self.right = [0]
        for j in sorted(range(len(stops)), key=stops.__getitem__, reverse=True):
            self.right.append(self.right[-1] | (1 << j))
        self.right.reverse()

    def active(self, lo, hi):
        return self.left[bisect_right(self.lo, hi)] & self.right[bisect_left(self.hi, lo)]

    def split(self, lo, hi):
        a, b = bisect_right(self.events, lo), bisect_right(self.events, hi)
        return (b - a, self.events[(a + b) // 2]) if b > a else (0, 0)


@dataclass(frozen=True)
class Result:
    optimum: int
    u: int
    v: int
    local: int
    base: int
    tested: int
    leaves: int


def choose(box):
    """Integer point in the box after exact interval projection."""
    a, b, c, d, e, f = box
    u = min(b, max(a, 0))
    y = max(c, u + e)
    z = min(d, u + f)
    check(y <= z)
    return u, min(z, max(y, 0))


def solve(all_boxes, cap):
    check(cap >= 1 and len(all_boxes) > 0)
    boxes = [p for b in all_boxes if (p := narrow(b)) is not None]
    m = len(boxes)
    if not m:
        return Result(0, 0, 0, 0, 0, 0, 0)
    axes = [Axis([x[i : i + 2] for x in boxes]) for i in range(0, 6, 2)]

    def bound(box):
        x, y, z = axes
        a, b, c, d, e, f = box
        return (x.active(a, b) & y.active(c, d) & z.active(e, f)).bit_count()

    base = bound((0,) * 6)
    best, x0, y0 = base, 0, 0
    heap = []
    tested = leaves = 0

    def add(b):
        nonlocal best, x0, y0, tested, leaves
        tested += 1
        box = narrow(b)
        if box is None:
            leaves += 1
            return
        high = bound(box)
        if high > best:
            u, v = choose(box)
            value = bound((u, u, v, v, v - u, v - u))
            check(value <= high)
            if value > best:
                best, x0, y0 = value, u, v
        if high <= best:
            leaves += 1
            return
        heappush(heap, (-high, box))

    add((-cap, cap) * 3)
    while heap:
        negative, box = heappop(heap)
        if -negative <= best:
            leaves += 1
            continue
        count, j, t = max(
            (n, i, x)
            for i, axis in enumerate(axes)
            for n, x in [axis.split(*box[2 * i : 2 * i + 2])]
        )
        check(count > 0 and box[2 * j] < t <= box[2 * j + 1])
        left, right = list(box), list(box)
        left[2 * j + 1] = t - 1
        right[2 * j] = t
        add(left)
        add(right)
    check(tested == 2 * leaves - 1 and best == sum(covers(x, x0, y0) for x in all_boxes))
    return Result(best, x0, y0, m, base, tested, leaves)


def witness(rows, truth, indices, units, u, v):
    """Second evaluation using unscaled rational scores for the original observations."""
    offsets = (0, Fraction(u, units), Fraction(v, units))
    val = []
    for i in sorted(set(indices)):
        y = tuple(Fraction.from_float(float(a)) + b for a, b in zip(rows[i], offsets, strict=True))
        val.append((int(i), int(truth[i]), y.index(max(y))))
    return val

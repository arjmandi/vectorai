"""A rational exchange algorithm for the best uniform decoder of expected overlap."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import comb, prod

from .rowan import check


def weights(nodes):
    return tuple(Q(1, prod(x - y for y in nodes if y != x)) for x in nodes)


def error(nodes, total):
    check(
        len(nodes) >= 2
        and tuple(sorted(set(nodes))) == nodes
        and 0 <= nodes[0]
        and nodes[-1] < total
    )
    return Q(total, prod(total - i for i in nodes)) / sum(map(abs, weights(nodes)))


def polynomial(nodes, values, degree):
    """Newton coefficients with successive abscissae in nodes."""
    work = list(map(Q, values))
    check(len(work) == len(nodes) > degree and len(set(nodes)) == len(nodes))
    out = [work[0]]
    for d in range(1, degree + 1):
        work = [
            (z - y) / (nodes[i + d] - nodes[i])
            for i, (y, z) in enumerate(zip(work[:-1], work[1:], strict=True))
        ]
        out.append(work[0])
    return tuple(out)


def evaluate(nodes, coef, k):
    t = coef[-1]
    for j in reversed(range(len(coef) - 1)):
        t = coef[j] + (k - nodes[j]) * t
    return t


def signs(x):
    return 1 if x > 0 else -1 if x < 0 else 0


@lru_cache(maxsize=256)
def curve(m, s):
    return tuple(Q(i, s - i) for i in range(m + 1))


@dataclass(frozen=True)
class Certificate:
    size: int
    total: int
    order: int
    nodes: tuple
    coef: tuple
    radius: Q
    rounds: int

    def bounds(self):
        y = curve(self.size, self.total)
        return tuple(v - evaluate(self.nodes, self.coef, k) for k, v in enumerate(y))

    def pair(self):
        if self.radius == 0:
            return ((self.size, Q(1), Q(1)),)
        w = weights(self.nodes)
        half = sum(map(abs, w)) / 2
        return tuple(
            (x, max(0, a) / half, max(0, -a) / half) for x, a in zip(self.nodes, w, strict=True)
        )

    def audit(self, match=True):
        m, s, h = self.size, self.total, self.order
        check(s >= 2 * m > 0 and h >= 0 and self.rounds >= 0)
        check(len(self.coef) == min(m, h) + 1 and tuple(sorted(set(self.nodes))) == self.nodes)
        check(self.nodes[0] >= 0 and self.nodes[-1] <= m)
        diff = self.bounds()
        check(max(map(abs, diff)) == self.radius and all(isinstance(v, Q) for v in self.coef))
        if h >= m:
            check(self.radius == 0 and self.nodes == tuple(range(m + 1)))
        else:
            check(len(self.nodes) == h + 2 and self.radius == error(self.nodes, s))
            for x, w in zip(self.nodes, weights(self.nodes), strict=True):
                check(diff[x] == signs(w) * self.radius)
        pair = self.pair()
        check(sum(p for x, p, q in pair) == sum(q for x, p, q in pair) == 1)
        check(all(min(p, q) >= 0 for x, p, q in pair))
        check(sum((p - q) * Q(x, s - x) for x, p, q in pair) == 2 * self.radius)
        for k in range(min(m, h) + 1):
            check(sum((p - q) * x**k for x, p, q in pair) == 0)
        if match:
            # At equal lengths all conjunction probabilities depend only on these two counts.
            check(s == 2 * m)
            for k in range(min(m, h) + 1):
                for i in range(k + 1):
                    j = k - i
                    check(sum((p - q) * comb(x, i) * comb(m - x, j) for x, p, q in pair) == 0)
        return self


def exchange(nodes, diff):
    h = max(range(len(diff)), key=lambda i: abs(diff[i]))
    check(h not in nodes)
    j = bisect_left(nodes, h)

    def same(k):
        return signs(diff[nodes[k]]) == signs(diff[h])

    if j == 0:
        discard = 0 if same(0) else len(nodes) - 1
    elif j == len(nodes):
        discard = j - 1 if same(j - 1) else 0
    else:
        discard = j - 1 if same(j - 1) else j
    return tuple(sorted((*nodes[:discard], h, *nodes[discard + 1 :])))


def minimize(m, h, total=None):
    s = 2 * m if total is None else total
    check(type(m) is int and type(s) is int and type(h) is int and 2 * m <= s and m > 0 and h >= 0)
    y = curve(m, s)
    if h >= m:
        nodes = tuple(range(m + 1))
        return Certificate(m, s, h, nodes, polynomial(nodes, y, m), Q(0), 0).audit(s == 2 * m)
    nodes = tuple(i * m // (h + 1) for i in range(h + 2))
    t = 0
    last = Q(-1)
    while True:
        e = error(nodes, s)
        check(last < e)
        v = [y[x] - signs(a) * e for x, a in zip(nodes, weights(nodes), strict=True)]
        sol = Certificate(m, s, h, nodes, polynomial(nodes, v, h), e, t)
        diff = sol.bounds()
        if max(map(abs, diff)) <= e:
            return sol.audit(s == 2 * m)
        nodes = exchange(nodes, diff)
        t += 1
        last = e


def enumerate_grid(m, h, s):
    check(m >= 1 and h >= 0 and s >= 2 * m)
    return max((error(x, s) for x in combinations(range(m + 1), h + 2)), default=Q(0))


def first(m):
    return max((Q(k, m) - Q(k, 2 * m - k)) / 2 for k in range(m + 1))


def continuous(h):
    return 0.5 * (3 - 8**0.5) ** h

"""Exact source-address ceilings for two ordered views under unit costs."""

from dataclasses import dataclass
from operator import index

from rapidfuzz.distance import LCSseq

from .native import extension


def subsequence(source, target):
    return LCSseq.similarity(source, target) == len(source)


def harmonic(x, total):
    return 2 * x / total if total else 0.0


def overlap(source, reference, indices):
    selected = tuple(source[i] for i in indices)
    return harmonic(LCSseq.similarity(selected, reference), len(selected) + len(reference))


@dataclass(frozen=True)
class Path:
    first: tuple
    second: tuple
    score1: float
    score2: float
    pinned: int

    @property
    def score(self):
        return (self.score1 + self.score2) / 2

    @property
    def nested(self):
        return set(self.first) <= set(self.second)


@dataclass(frozen=True)
class Pair:
    first: tuple
    second: tuple
    common: tuple

    def point(self):
        return len(self.first), len(self.second), len(self.common)


def balanced(source, refs):
    if len(refs) != 2:
        raise ValueError("Need two distinct levels")
    vocabulary = {}

    def encode(row):
        return [vocabulary.setdefault(item, len(vocabulary)) for item in row]

    s, t, r = (encode(x) for x in (source, *refs))
    a, visits, largest, traces = extension("two_alignments").frontier(s, t, r)
    pairs = []
    for x, y, z, u, v in a:
        p = Pair(tuple(u), tuple(v), tuple(sorted(set(u) & set(v))))
        assert p.point() == (x, y, z)
        for loc, ref in ((u, t), (v, r)):
            assert loc == sorted(set(loc))
            assert subsequence([s[i] for i in loc], ref)
        pairs.append(p)
    return Planner(tuple(pairs), len(t), len(r), visits, largest, traces)


def extract(indices, shared, n):
    present = set(shared[:n])
    for i in indices:
        if len(present) == n:
            break
        present.add(i)
    assert len(present) == n
    return tuple(sorted(present))


@dataclass(frozen=True)
class Planner:
    pairs: tuple
    m: int
    n: int
    visits: int
    largest: int
    traces: int

    def ceiling(self, budget1, budget2, weight=0.5):
        c, d = index(budget1), index(budget2)
        if c < 0 or d < 0 or not 0 <= weight <= 1:
            raise ValueError("Invalid budget or weight")
        best = None
        for i, p in enumerate(self.pairs):
            x, y, z = p.point()
            for u in range(min(c, d, x) + 1):
                v = min(y, d - u + min(u, z))
                shared = min(u, v, z)
                size = u + v - shared
                first = harmonic(u, u + self.m)
                second = harmonic(v, size + self.n)
                key = (
                    weight * first + (1 - weight) * second,
                    shared,
                    first,
                    second,
                    -size,
                    -i,
                    u,
                    v,
                )
                if best is None or key > best:
                    best = key
        _, shared, a, b, _, neg, u, v = best
        p = self.pairs[-neg]
        f = extract(p.first, p.common, u)
        g = extract(p.second, p.common, v)
        keep = tuple(sorted(set(f) | set(g)))
        return Path(f, keep, a, b, shared)

    def separate(self, budget1, budget2):
        c, d = index(budget1), index(budget2)
        if min(c, d) < 0:
            raise ValueError("Negative budget")
        p = max(self.pairs, key=lambda p: (len(p.first), len(p.second), len(p.common)))
        x, y, _ = p.point()
        # Independent optima always coexist when the budget does not charge the union.
        assert all(len(q.second) <= y for q in self.pairs)
        u, v = min(x, c), min(y, d)
        p = max(
            (q for q in self.pairs if len(q.first) >= u and len(q.second) >= v),
            key=lambda q: len(q.common),
        )
        f = extract(p.first, p.common, u)
        g = extract(p.second, p.common, v)
        return Path(f, g, harmonic(u, u + self.m), harmonic(v, v + self.n), len(set(f) & set(g)))

    def append(self, source, refs, budget1, budget2):
        if budget1 > budget2:
            raise ValueError("The first budget cannot exceed the second for this baseline")
        independent = self.separate(budget1, budget2)
        first = independent.first
        rest = sorted(set(independent.second) - set(first))
        indices = tuple(sorted(first + tuple(rest[: budget2 - len(first)])))
        return Path(
            first,
            indices,
            independent.score1,
            overlap(source, refs[1], indices),
            independent.pinned,
        )

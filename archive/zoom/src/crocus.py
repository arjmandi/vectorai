"""Exact logic for multi-excerpt containment questions and prices of proving a contrast."""

from dataclasses import dataclass
from functools import lru_cache

from .anemone import inside, valid
from .aster import Labels, bits, flag

CAP = 224
UNITS = ("calls", "words", "blend")
ZERO = (0, 0, 0)


def price(calls, words):
    return calls, words, words + 64 * calls


def total(a, b):
    return tuple(i + j for i, j in zip(a, b, strict=True))


def cheaper(a, b):
    return b if a is None else tuple(min(i, j) for i, j in zip(a, b, strict=True))


def maxima(runs):
    """Keep distinct inclusion-maximal physical pieces, without ever joining them."""
    out = []
    for a, b in sorted(runs, key=lambda v: (v[0], -v[1])):
        valid(0 <= a < b)
        if not out or b > out[-1][1]:
            out.append((a, b))
    return tuple(out)


def words(frontier):
    """Size of a union of positions. Input is a canonical frontier."""
    prev = 0
    size = 0
    for a, b in frontier:
        valid(b > prev)
        size += b - max(a, prev)
        prev = b
    return size


def width(query):
    return words(maxima(query))


def remains(query, no):
    return tuple(r for r in query if not any(inside(r, v) for v in no))


def implies(x, y):
    # Every possible witness for one piece of x is also a witness for y.
    return all(any(inside(a, b) for b in y) for a in x)


def actual(witnesses, query):
    return any(inside(x, y) for x in witnesses for y in query)


@dataclass(frozen=True)
class Evidence:
    negative: tuple = ()
    clauses: tuple = ()

    def status(self, query):
        """True for forced yes, empty tuple for forced no, residual frontier otherwise."""
        q = remains(query, self.negative)
        if any(implies(p, q) for p in self.clauses):
            return True
        return q

    def add(self, query, bit):
        q = self.status(query)
        if q is True or not q:
            valid(bit == bool(q))
            return self
        if bit:
            kept = tuple(p for p in self.clauses if not implies(q, p))
            return Evidence(self.negative, tuple(sorted((*kept, q))))
        no = maxima((*self.negative, *q))
        reduced = tuple(sorted({remains(p, no) for p in self.clauses}))
        valid(all(reduced))
        keep = tuple(p for p in reduced if not any(s != p and implies(s, p) for s in reduced))
        return Evidence(no, keep)

    def needs(self, frames):
        valid(len(frames) % 2 == 0)
        k = len(frames) // 2
        status = tuple(map(self.status, frames))
        needed = []
        answer = []
        for j in range(k):
            a, b = status[j], status[j + k]
            if a == b:
                answer.append(0)
            elif (a is True or not a) and (b is True or not b):
                answer.append(int(bool(a)) - int(bool(b)))
            else:
                answer.append(None)
                if a is not True and a:
                    needed.append(j)
                if b is not True and b:
                    needed.append(j + k)
        return tuple(answer), tuple(needed), status


def positive(required, offers):
    """Buy true witnesses with minimum price separately for each price schedule."""
    best = {0: ZERO}
    for cover, length in offers:
        included = required & cover
        if included:
            for prev, v in tuple(best.items()):
                t = prev | included
                best[t] = cheaper(best.get(t), total(v, price(1, length)))
    return best.get(required)


def negatives(items, cap=CAP):
    """Exact set partition for the false observations, charging repeated loads."""
    q = maxima(items)
    if not q:
        return ZERO
    n = len(q)
    size = words(q)
    if cap is None or size <= cap:
        return price(1, size)
    valid(cap > 0 and all(b - a <= cap for a, b in q))

    @lru_cache(None)
    def area(mask):
        return words(tuple(q[j] for j in bits(mask)))

    @lru_cache(None)
    def dp(mask):
        a = area(mask)
        if a <= cap:
            return price(1, a)
        lower = price((a + cap - 1) // cap, a)
        best = None
        # The lowest-index member determines a unique part of every partition.
        low = mask & -mask
        rest = mask ^ low
        # Enumerate small-index pieces first, useful for consecutive overlaps.
        group = 0
        while True:
            first = group | low
            w = area(first)
            if w <= cap:
                v = total(price(1, w), dp(mask ^ first))
                best = cheaper(best, v)
                if best == lower:
                    break
            if group == rest:
                break
            group = (group - rest) & rest
        valid(best is not None)
        return best

    return dp((1 << n) - 1)


def minimum(frames, truth, delta, cap=CAP):
    """Retrospective costs only. None of the decision rules can call this function."""
    valid(
        all(
            maxima(x) == x and all(a[1] <= b[0] for a, b in zip(x, x[1:], strict=False))
            for x in frames
        )
    )
    v = Labels.make(frames)
    k = len(frames) // 2
    hits = tuple(int(actual(truth, x)) for x in frames)
    valid(delta == tuple(a - b for a, b in zip(hits[:k], hits[k:], strict=True)))
    valid(cap is None or all(b - a <= cap for a, b in v.runs))
    offers = []
    for a, b in truth:
        cover = flag(i for i, f in enumerate(frames) if actual(((a, b),), f))
        if cover:
            offers.append((cover, b - a))
    yes = flag(i for i, r in enumerate(v.runs) if actual(truth, (r,)))
    opt = None
    for need, deny in v.options(delta):
        if deny & yes:
            continue
        pos = positive(need, offers)
        if pos is None:
            continue
        goods = negatives([v.runs[i] for i in bits(deny)], cap)
        opt = cheaper(opt, total(pos, goods))
    valid(opt is not None)
    return opt

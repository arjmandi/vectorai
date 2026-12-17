"""Exact possible display outcomes for arbitrary sets of matching intervals."""

from bisect import bisect_right
from dataclasses import dataclass

from .anemone import Class, inside, valid


def minimal(regions):
    z = set(regions)
    return tuple(sorted(x for x in z if not any(x != y and inside(y, x) for y in z)))


def visible(hit, allowed, frames):
    """Union closure. A positive observation may witness itself. So may an allowed run."""
    masks = {}
    for i, f in enumerate(frames):
        for x in f:
            masks[x] = masks.get(x, 0) | (1 << i)

    def forces(x):
        bits = 0
        for y, b in masks.items():
            if inside(x, y):
                bits |= b
        return bits

    required = 0
    for p in hit:
        valid(allowed(p))
        required |= forces(p)
    possible = {required}
    for x, h in masks.items():
        if h & ~required and allowed(x):
            z = forces(x)
            possible |= {k | z for k in possible}
    return possible


@dataclass(frozen=True)
class Partial:
    hit: tuple
    free: Class

    @classmethod
    def from_bits(cls, probes, answers):
        yes = []
        no = []
        for x, flag in zip(probes, answers, strict=True):
            valid(0 <= x[0] < x[1])
            (yes if flag else no).append(x)
        free = Class.make(None, no)
        valid(all(free.applies(p) for p in yes))
        return cls(minimal(yes), free)

    def many(self, frames):
        return visible(self.hit, self.free.applies, frames)

    def single(self):
        if not self.hit:
            return self.free
        a = max(x[0] for x in self.hit)
        b = min(x[1] for x in self.hit)
        valid(a < b and self.free.applies((a, b)))
        return Class((a, b), self.free.left, self.free.reach)


@dataclass(frozen=True)
class Grid:
    pages: tuple
    size: int

    def __post_init__(self):
        valid(self.pages[0] == 0 and len(self.pages) >= 2 and self.size >= 0)
        valid(all(a < b for a, b in zip(self.pages, self.pages[1:], strict=False)))

    def cell(self, a):
        j = bisect_right(self.pages, a) - 1
        valid(0 <= j < len(self.pages) - 1)
        p, q = self.pages[j : j + 2]
        if self.size == 0:
            return p, q
        k = p + ((a - p) // self.size) * self.size
        return (k, min(q, k + self.size))

    def hull(self, x):
        a, b = x
        j = bisect_right(self.pages, a)
        valid(0 < j < len(self.pages) and a < b <= self.pages[j])
        return (self.cell(a)[0], self.cell(b - 1)[1])

    def cost(self):
        count = total = 0
        for a, b in zip(self.pages, self.pages[1:], strict=False):
            n = (b - a + self.size - 1) // self.size if self.size else 1
            count += n
            total += n * (n + 1) // 2
        return count, total

    def complete(self, spans):
        return Complete(self, minimal(self.hull(x) for x in spans))


@dataclass(frozen=True)
class Complete:
    grid: Grid
    hit: tuple

    def many(self, frames):
        def allowed(x):
            z = self.grid.hull(x)
            return any(inside(p, z) for p in self.hit)

        return visible(self.hit, allowed, frames) if self.hit else {0}

    def single(self):
        valid(len(self.hit) <= 1)
        if not self.hit:
            return Class.known()
        a, b = self.hit[0]
        return Class.aligned(self.grid.cell(a), self.grid.cell(b - 1))

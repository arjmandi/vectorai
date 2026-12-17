"""Sharp effects of changing a display with only interval-containment observations."""

from bisect import bisect_right
from dataclasses import dataclass
from math import inf


def valid(x):
    if not x:
        raise ValueError("Invalid interval evidence")


def inside(inner, outer):
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def contains(runs, item):
    return item is not None and any(inside(item, s) for s in runs)


@dataclass(frozen=True)
class Class:
    hull: tuple | None
    left: tuple = ()
    reach: tuple = ()
    absent: bool = False

    @classmethod
    def make(cls, hull, forbidden):
        # A monotone envelope handles every forbidden aperture at once.
        if hull is not None:
            valid(0 <= hull[0] < hull[1])
        left = []
        reach = []
        for a, b in sorted(forbidden):
            valid(0 <= a < b and (hull is None or not inside(hull, (a, b))))
            if not reach or b > reach[-1]:
                left.append(a)
                reach.append(b)
        return cls(hull, tuple(left), tuple(reach))

    @classmethod
    def known(cls):
        return cls(None, absent=True)

    @classmethod
    def observe(cls, probes, answers):
        yes = []
        no = []
        for item, ok in zip(probes, answers, strict=True):
            valid(0 <= item[0] < item[1])
            (yes if ok else no).append(item)
        if not yes:
            return cls.make(None, no)
        return cls.make((max(u for u, v in yes), min(v for u, v in yes)), no)

    @classmethod
    def aligned(cls, first, last):
        """One or more consecutive cells, specified by the outer two only."""
        valid(first[0] < first[1] and last[0] < last[1] and (first == last or first[1] <= last[0]))
        if first == last:
            return cls.make(first, ())
        return cls.make((first[0], last[1]), ((first[1], last[1]), (first[0], last[0])))

    def cut(self, a):
        i = bisect_right(self.left, a)
        return max(a, self.reach[i - 1]) if i else a

    def applies(self, trial):
        if trial is None:
            return self.hull is None
        a, b = trial
        return (
            not self.absent
            and 0 <= a < b
            and (self.hull is None or inside(trial, self.hull))
            and b > self.cut(a)
        )


def score(items, span):
    if span is None:
        return 0
    return sum(c for a, b, c in items if a <= span[0] and span[1] <= b)


def endpoints(spec, items, negative=True):
    low = set()
    high = set()
    if spec.absent:
        return [], []
    if spec.hull is not None:
        low.add(spec.hull[0])
        high.add(spec.hull[1])
    for a, b, c in items:
        valid(0 <= a < b)
        if negative and c >= 0:
            continue
        if spec.hull is not None:
            a = max(a, spec.hull[0])
            b = min(b, spec.hull[1])
        if a < b:
            low.add(a)
            high.add(b)
    return sorted(low), sorted(high)


def signed(spec, items):
    """Two endpoint enumeration. A null class has zero available and needs no source sentinel."""
    best = score(items, spec.hull)
    witness = spec.hull
    low, high = endpoints(spec, items)
    for a in low:
        for b in high[bisect_right(high, spec.cut(a)) :]:
            v = score(items, (a, b))
            if v < best:
                best = v
                witness = (a, b)
    return best, witness


class PrefixMin:
    """Add on a prefix. Query the minimum and one minimizing index on a suffix."""

    def __init__(self, n):
        valid(n > 0)
        self.n = n
        self.width = 1 << ((n - 1).bit_length())
        self.base = [0] * (2 * self.width)
        self.offset = [0] * (2 * self.width)
        self.where = [0] * (2 * self.width)
        for i in range(self.width):
            self.where[self.width + i] = i
            if i >= n:
                self.base[self.width + i] = inf
        for j in range(self.width - 1, 0, -1):
            self._pull(j)

    def _pull(self, j):
        a, b = j * 2, j * 2 + 1
        k = a if self.base[a] <= self.base[b] else b
        self.base[j] = self.offset[j] + self.base[k]
        self.where[j] = self.where[k]

    def add(self, k, x):
        valid(0 <= k <= self.n)
        j = 1
        left = 0
        right = self.width
        while 0 < k - left < right - left:
            mid = (left + right) // 2
            j *= 2
            if k <= mid:
                right = mid
            else:
                self.base[j] += x
                self.offset[j] += x
                j += 1
                left = mid
        if k == right:
            self.base[j] += x
            self.offset[j] += x
        while j > 1:
            j //= 2
            self._pull(j)

    def least(self, k):
        valid(0 <= k < self.n)
        j = 1
        left = 0
        right = self.width
        carry = 0
        best = (inf, self.n)
        while left < k:
            mid = (left + right) // 2
            carry += self.offset[j]
            j *= 2
            if k < mid:
                best = min(best, (carry + self.base[j + 1], self.where[j + 1]))
                right = mid
            else:
                j += 1
                left = mid
        return min(best, (carry + self.base[j], self.where[j]))


def sweep(spec, items):
    low, high = endpoints(spec, items)
    best = score(items, spec.hull)
    witness = spec.hull
    if not high:
        return best, witness
    arr = sorted(items)
    ix = 0
    tre = PrefixMin(len(high))
    for a in low:
        while ix < len(arr) and arr[ix][0] <= a:
            _, b, c = arr[ix]
            tre.add(bisect_right(high, b), c)
            ix += 1
        lft = bisect_right(high, spec.cut(a))
        if lft < len(high):
            val, pos = tre.least(lft)
            if val < best:
                best = val
                witness = (a, high[pos])
    return best, witness


def patterns(spec, frames):
    """Return one bit for each display. Every admissible joint outcome is included."""
    if spec.absent:
        return {0}
    out = {0} if spec.hull is None else set()
    merged = {}
    for i, f in enumerate(frames):
        for v in f:
            merged[v] = merged.get(v, 0) | (1 << i)
    intervals = [(a, b, w) for (a, b), w in merged.items()]
    low, high = endpoints(spec, intervals, negative=False)
    for a in low:
        cut = bisect_right(high, spec.cut(a))
        if cut == len(high):
            continue
        live = [(b, w) for u, b, w in intervals if u <= a < b]
        for b in high[cut:]:
            flags = 0
            for r, w in live:
                if b <= r:
                    flags |= w
            if flags or spec.hull is not None:
                out.add(flags)
    valid(out)
    return out

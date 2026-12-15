"""Portable quotation positions, defined only for the same non-whitespace stream."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate


def visible(text):
    return "".join(text.split())


@dataclass(frozen=True)
class Surface:
    lines: tuple[str, ...]
    compact: str
    boundaries: tuple[int, ...]

    @classmethod
    def from_lines(cls, sentences):
        lines = tuple(visible(s) for s in sentences)
        boundaries = (0, *accumulate(map(len, lines)))
        return cls(lines, "".join(lines), boundaries)

    def locate(self, j):
        if not 0 <= j < len(self.lines):
            raise IndexError("Unknown sentence")
        a, b = self.boundaries[j : j + 2]
        if a >= b:
            raise ValueError("No visible position")
        return a, b

    def enclosing(self, interval):
        a, b = interval
        if not 0 <= a < b <= len(self.compact):
            raise ValueError("Check bounds")
        first = bisect_right(self.boundaries, a) - 1
        stop = bisect_left(self.boundaries, b)
        return self.boundaries[first], self.boundaries[stop]


def carry(old, new, j):
    if old.compact != new.compact:
        raise ValueError("Changed visible stream")
    return old.locate(j)


def block(i, n, depth):
    """Integer positions with this exact dyadic cell prefix, as a half-open interval."""
    if not 0 <= i < n or not 0 <= depth <= 64:
        raise ValueError("Check index, length and depth")
    m = 1 << depth
    cell = i * m // n
    return (cell * n + m - 1) // m, ((cell + 1) * n + m - 1) // m


def interval(a, b, n, depth):
    if a >= b:
        raise ValueError("Nonempty span required")
    return block(a, n, depth)[0], block(b - 1, n, depth)[1]


def forced(i, n):
    """Minimum dyadic prefix certifying one possible position, allowing a zero-bit leaf."""
    if not 0 <= i < n or n > 1 << 64:
        raise ValueError("Invalid source position")
    cap = (n - 1).bit_length()
    if cap == 0:
        return 0
    a, b = block(i, n, cap - 1)
    return cap - 1 if b - a == 1 else cap


def merge(spans):
    """Canonical union. Adjacent spans coalesce even when sentence boundaries differ."""
    items = []
    for a, b in sorted(spans):
        if a < 0 or a >= b:
            raise ValueError("Malformed span")
        if items and a <= items[-1][1]:
            items[-1][1] = max(items[-1][1], b)
        else:
            items.append([a, b])
    return tuple(map(tuple, items))


def common(x, y):
    """Length of the intersection of two canonical lists, including disconnected excerpts."""
    i = j = total = 0
    while i < len(x) and j < len(y):
        a, b = x[i]
        c, d = y[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        if d <= b:
            j += 1
    return total


def evaluate(prediction, truth):
    """Arguments map a title to a sequence of positive-length intervals."""
    hit = shown = target = 0
    for t in prediction.keys() | truth.keys():
        picked = merge(prediction.get(t, ()))
        reference = merge(truth.get(t, ()))
        hit += common(picked, reference)
        shown += sum(b - a for a, b in picked)
        target += sum(b - a for a, b in reference)
    if target <= 0:
        raise ValueError("No reference units")
    return dict(
        exact=int(shown == hit == target),
        complete=int(hit == target),
        extra=shown - hit,
        missing=target - hit,
        shown=shown,
        target=target,
        precision=hit / shown if shown else 0.0,
        recall=hit / target,
        f1=2 * hit / (shown + target),
    )


def substring(new, text, unique=False):
    a = new.compact.find(text)
    if not text or a < 0 or (unique and new.compact.find(text, a + 1) >= 0):
        return None
    return (a, a + len(text))


def largest_overlap(new, text):
    """Strongest whole-sentence baseline using character multiset F1."""
    from collections import Counter

    if not new.lines:
        return None
    counts = Counter(text)
    scores = []
    for line in new.lines:
        n = len(line) + len(text)
        scores.append((counts & Counter(line)).total() / n if n else 0.0)
    j = max(range(len(scores)), key=scores.__getitem__)
    return new.locate(j) if new.lines[j] else None

"""Exact, source-contiguous views of a known ordered request.

For a new request start with Postings(source).query(request). Honest output
is a subsequence score and a source interval, never a truth probability.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from .native import extension


def engine():
    return extension("window_match")


def ids(x, rank=1):
    a = np.asarray(x)
    if a.ndim != rank or (
        a.size and (a.dtype.kind not in "iu" or a.min() < -(2**31) or a.max() >= 2**31)
    ):
        raise ValueError("Check integral term IDs or source coordinates")
    return np.ascontiguousarray(a, dtype=np.int32)


@dataclass
class Sequence:
    size: int
    optimum: np.ndarray
    starts: np.ndarray
    count: np.ndarray
    regret: int
    knots: np.ndarray
    probes: np.ndarray
    work: dict

    @classmethod
    def load(cls, size, data):
        widths, starts, count = data.pop("minimum").T
        regret = data.pop("regret")
        trace, probes = data.pop("trace"), data.pop("probes")
        if (
            not (0 <= regret <= len(widths))
            or not np.all(np.diff(widths) > 0)
            or not np.all(
                (widths >= 1)
                & (widths <= size)
                & (starts >= 0)
                & (starts + widths <= size)
                & (count >= 1)
            )
            or trace[0, 0] != 0
            or trace[-1, 0] != size
            or np.any(np.diff(trace[:, 0]) <= 0)
            or np.any(trace[:, 1] < 0)
            or np.any(np.diff(trace[:, 1]) > 0)
            or np.any(np.diff(trace.sum(1)) < 0)
            or trace[-1, 1] != 0
            or not np.any((probes[:, 0] == regret) & (probes[:, 1] == 0))
            or (regret and not np.any((probes[:, 0] == regret - 1) & (probes[:, 1] > 0)))
        ):
            raise ArithmeticError("Invalid optimality trace")
        return cls(size, widths, starts, count, regret, trace, probes, data)

    def spans(self, widths):
        """Positions in [start, stop). Grow left as far as the next knot permits."""
        w = ids(widths)
        if np.any((w < 0) | (w > self.size)):
            raise ValueError("Width out of range")
        k = np.searchsorted(self.knots[:, 0], w, side="right") - 1
        hi = np.minimum(k + 1, len(self.knots) - 1)
        s = np.maximum(self.knots[k, 1] - (w - self.knots[k, 0]), self.knots[hi, 1])
        return np.column_stack((s, s + w))

    def best(self, widths):
        w = ids(widths)
        if np.any((w < 0) | (w > self.size)):
            raise ValueError("Width out of range")
        return np.searchsorted(self.optimum, w, side="right")


class Windows:
    def __init__(self, n, events):
        self.events = ids(events, 2)
        self.n = index(n)
        self.flow = engine().Field(self.n, self.events)

    def index(self, step=32):
        return engine().Snapshot(self.flow, index(step))

    def at(self, width, level, trim=True):
        """All feasible starts as inclusive integer intervals."""
        return self.flow.valid(index(width), index(level), trim)

    def progressive(self, trim=True):
        return Sequence.load(self.n, self.flow.nest(trim))

    def score(self, start, stop):
        return self.flow.score(index(start), index(stop))


class Postings:
    def __init__(self, source):
        a = ids(source)
        self.n = len(a)
        self.book = engine().Postings(a)

    def query(self, request):
        return Windows(self.n, self.book.emit(ids(request)))


def ordered(source, request):
    """Convenience for single hashable-token requests. Both inputs use one vocabulary."""
    mapper = {}
    x = [mapper.setdefault(v, len(mapper)) for v in source]
    y = [mapper.get(v, -1) for v in request]
    return Postings(x).query(y)

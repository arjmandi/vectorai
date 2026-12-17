"""Physical cells within passages and an order ideal of observed apertures."""

from dataclasses import dataclass

import numpy as np

from .azalea import shortlist
from .guten import WIDTHS, check


@dataclass(frozen=True)
class Cells:
    limits: np.ndarray
    page: np.ndarray

    @classmethod
    def make(cls, shelf, guard, minimum=1, maximum=None):
        check(minimum >= 1 and (maximum is None or minimum <= maximum))
        s = np.union1d(shelf.ptr, guard.bounds)
        check(s[0] == 0 and s[-1] == shelf.n)
        if minimum > 1:
            hard = set(shelf.ptr)
            keep = [0]
            for t in s[1:]:
                if t in hard or t - keep[-1] >= minimum:
                    keep.append(t)
            s = np.asarray(keep)
        if maximum is not None:
            # Divide only long survivors. Exact source words are never copied or discarded.
            spans = np.diff(s)
            count = (spans + maximum - 1) // maximum
            ix = np.repeat(np.arange(len(count)), count)
            k = np.arange(len(ix)) - (np.cumsum(count) - count)[ix]
            s = np.r_[s[ix] + k * spans[ix] // count[ix], s[-1]]
            check((np.diff(s) <= maximum).all())
        page = shelf.ptr.searchsorted(s[:-1], "right") - 1
        check((np.diff(s) > 0).all() and (s[1:] <= shelf.ptr[page + 1]).all())
        return cls(s, page)

    def locate(self, spans):
        a, b = np.asarray(spans).T
        check(((0 <= a) & (a < b) & (b <= self.limits[-1])).all())
        return np.column_stack(
            (self.limits.searchsorted(a, "right") - 1, self.limits.searchsorted(b, "left"))
        )

    def active(self, regions, extra=0):
        check(isinstance(extra, int) and extra >= 0 and len(regions) > 0)
        pairs = self.locate(regions)
        all_ids = []
        for a, b in pairs:
            check(self.page[a] == self.page[b - 1])
            hit = np.arange(max(0, a - extra), min(len(self.page), b + extra))
            all_ids.extend(hit[self.page[hit] == self.page[a]])
        return np.unique(all_ids)

    def intervals(self, active, count, maxwidth=WIDTHS[-1]):
        """All subintervals of up to count consecutive covered cells, no cross-passage joins."""
        check(count > 0 and maxwidth >= 1 and active.ndim == 1 and len(active) > 0)
        check(active[0] >= 0 and active[-1] < len(self.page) and np.all(np.diff(active) > 0))
        pairs = []
        for n in range(1, min(count, len(active)) + 1):
            a = active[: len(active) - n + 1]
            b = active[n - 1 :]
            ok = (
                (b + 1 - a == n)
                & (self.page[a] == self.page[b])
                & (self.limits[b + 1] - self.limits[a] <= maxwidth)
            )
            pairs.append(np.column_stack((a[ok], b[ok] + 1)))
        return np.concatenate(pairs)


def cores(d, steps=8, context=True):
    top = shortlist(d, k=steps)
    x, y = ("lo", "hi") if context else ("left", "right")
    rows = [np.take_along_axis(d[key], top, axis=1) for key in (x, y)]
    return np.stack(rows, axis=2)

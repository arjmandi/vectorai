"""Physical answers from the original reader inputs. No supervision or proposal ranks."""

from dataclasses import dataclass

import numpy as np

from .caraway_scope import CUT
from .guten import check
from .native import extension

PIECES = (30, 256)
SIZE = 6
FAMILIES = (1, 2, 3, SIZE)


@dataclass
class Page:
    ids: np.ndarray
    costs: np.ndarray
    windows: tuple

    def __post_init__(self):
        n = len(self.ids)
        check(n == len(self.costs) and self.ids.ndim == self.costs.ndim == 1)
        check(self.ids.dtype.kind in "iu" and self.costs.dtype.kind in "iu")
        check(np.all(self.ids[1:] >= self.ids[:-1]) and (self.ids >= 0).all())
        check((self.costs >= -1).all() and (self.costs <= 256).all() and len(self.windows) <= 16)
        check(all(0 <= a < b <= n for a, b in self.windows))
        self.legal = np.ones(n + 1, bool)
        if n > 1:
            self.legal[1:-1] = self.ids[1:] != self.ids[:-1]
        self.ptr = np.r_[0, np.cumsum(self.costs.clip(0), dtype="i8")]
        self.field = extension("mulberry").Page(self.costs, self.legal, self.windows)

    @classmethod
    def from_reader(cls, p):
        c = np.full(len(p.ids), -1, "i")
        windows = []
        d = p.info
        for i, (a, b, size, prefix, _, _) in enumerate(d["data"]):
            s, t = d["ptr"][i : i + 2]
            check(t - s == b - a and 0 <= a <= b <= len(c))
            if not size:
                check(a == b)
                continue
            v = d["sizes"][s:t]
            check(a < b and int(v.sum()) + prefix + 1 == size <= 256)
            check(np.all((c[a:b] == -1) | (c[a:b] == v)))
            c[a:b] = v
            windows.append((int(a), int(b)))
        obj = cls(p.ids, c, tuple(windows))
        check(np.array_equal(obj.legal[1:], (p.bits & CUT) == 0))
        return obj

    def count(self, limit):
        m, distinct, repeated = self.field.count(limit)
        return m, tuple(map(int, distinct)), tuple(map(int, repeated))

    def verify_single(self, limit):
        """Independent mask and unique physical pairs, including split source tokens."""
        found = []
        for a, b in self.windows:
            pos = np.flatnonzero(self.costs[a:b] > 0) + a
            x = pos[self.legal[pos]]
            y = pos[self.legal[pos + 1]] + 1
            q = self.ptr[y][None, :] - self.ptr[x][:, None]
            i, j = np.nonzero((q >= 1) & (q <= limit))
            found.append(x[i].astype("i8") * (len(self.ids) + 1) + y[j])
        all_pairs = np.concatenate(found) if found else np.empty(0)
        _, one, many = self.count(limit)
        check(one[1] == len(np.unique(all_pairs)) and many[1] == len(all_pairs))
        return one[1], many[1]

    def witness(self, unit, limit):
        if not unit:
            return False
        end = 0
        for a, b in unit:
            if not 0 <= end <= a < b <= len(self.ids):
                return False
            if not self.legal[a] or not self.legal[b] or min(self.costs[a], self.costs[b - 1]) <= 0:
                return False
            if self.ptr[b] - self.ptr[a] > limit:
                return False
            end = b
        return any(left <= unit[0][0] and unit[-1][1] <= right for left, right in self.windows)


def counts(page, probe):
    out = []
    c = page.costs
    for limit in PIECES:
        many, physical, with_copies = page.count(limit)
        if probe:
            page.verify_single(limit)
        check(physical[0] == 1 and with_copies[0] == len(page.windows))
        record = dict(
            pieces=limit,
            windows=len(page.windows),
            maximal=many,
            positions=int((c >= 0).sum()),
            positive=int((c > 0).sum()),
            appearances=sum(b - a for a, b in page.windows),
            sampled=int(probe),
            checked=physical[1] if probe else 0,
        )
        for tag, group in zip(("unique", "copies"), (physical, with_copies), strict=True):
            record.update({tag + str(i): int(t) for i, t in enumerate(group)})
        out.append(record)
    check(all(out[0][k] <= out[1][k] for k in out[0]))
    return out

"""Literal ceilings measured with a single reference. No deployable reader."""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .guten import WIDTHS, check
from .native import extension

METHODS = ("guard_chunk", "guard_book", "raw_chunk", "raw_book")
PIECES = (1, 2, 4, 8, -1)


@dataclass
class Index:
    code: dict
    x: np.ndarray
    ptr: np.ndarray
    left: np.ndarray
    right: np.ndarray
    part: np.ndarray
    tally: np.ndarray

    @classmethod
    def make(cls, s):
        code = {}
        x = np.fromiter(
            (code.setdefault(t, len(code) + 1) for t in chain.from_iterable(s.words)), "i"
        )
        ptr = np.cumsum([0, *map(len, s.words)], dtype="i")
        part = np.repeat(np.arange(len(s.bounds) - 1, dtype="i"), np.diff(s.bounds))
        check(len(ptr) == len(part) + 1 and ptr[-1] == len(x))
        return cls(
            code, x, ptr, s.guard.left, s.guard.right, part, np.bincount(x, minlength=len(code) + 1)
        )

    def search(self, question, reference):
        cap = len(self.code) + 1
        code = {}

        def num(t):
            if t in self.code:
                return self.code[t]
            return code.setdefault(t, cap + len(code))

        y = np.asarray([num(t) for t in reference], "i")
        q = np.asarray([num(t) for t in set(question)], "i")
        check(0 < len(y) <= 512)
        mask = np.ones(cap + len(code), "i")
        mask[q] = 0
        count = np.bincount(y, minlength=len(mask))
        have = np.pad(self.tally, (0, len(code)))
        wins, costs = extension("cilantro").run(
            self.x, self.ptr, self.left, self.right, self.part, y, mask
        )
        gaps = extension("cilantro").gaps(costs, np.ones_like(y))
        free = extension("cilantro").gaps(costs, mask[y])
        check(
            (free <= gaps).all()
            and (np.diff(gaps, axis=0) <= 0).all()
            and (np.diff(gaps, axis=1) <= 0).all()
        )
        check((np.diff(free, axis=0) <= 0).all() and (np.diff(free, axis=1) <= 0).all())
        check(np.array_equal(wins[0, :, 4], gaps[0] == 0))
        check(np.array_equal(wins[0, :, 4], costs[0, len(y)] <= np.asarray(WIDTHS)))
        # A rare reference token provides an independent complete search for the full sequence.
        j = int(np.argmin(have[y]))
        starts = np.flatnonzero(self.x == y[j]) - j
        starts = starts[(starts >= 0) & (starts + len(y) <= len(self.x))]
        for pos, z in enumerate(y):
            if not len(starts):
                break
            starts = starts[self.x[starts + pos] == z]
        lengths = []
        if len(starts):
            first = self.ptr.searchsorted(starts, "right") - 1
            last = self.ptr.searchsorted(starts + len(y), "left")
            feasible = (self.ptr[first] == starts) & (self.ptr[last] == starts + len(y))
            lengths = last[feasible] - first[feasible]
        check(np.array_equal(wins[3, :, 4], min(lengths, default=225) <= np.asarray(WIDTHS)))
        missing = np.maximum(0, count - have)
        info = dict(
            tokens=len(y),
            nonquestion=int(mask[y].sum()),
            oov=int((have[y] == 0).sum()),
            missing=int(missing.sum()),
            missing_fresh=int(missing @ mask),
            vocab=int((have[y] > 0).all()),
            multiset=int(not missing.any()),
            multiset_fresh=int(missing @ mask == 0),
            subsequence=int(in_order(self.x, y)),
            substring=int(len(starts) > 0),
            whole=int(len(lengths) > 0),
        )
        check(
            info["whole"]
            <= info["substring"]
            <= info["subsequence"]
            <= info["multiset"]
            <= info["vocab"]
        )
        check((gaps == 0).sum() == 0 or info["vocab"] == 1)
        check((free == 0).sum() == 0 or (have[y][mask[y] > 0] > 0).all())
        data = np.zeros((4, 3, 4))
        for (u, level), _ in np.ndenumerate(wins[..., 0]):
            one = wins[u, level]
            data[u, level, 2] = one[4]
            for k in range(2):
                a, b = one[2 * k : 2 * k + 2]
                check(0 <= a <= b < len(self.ptr) and b - a <= WIDTHS[level])
                if u in (0, 1):
                    check(self.left[a] == a and self.right[b] == b)
                if u in (0, 2) and b > a:
                    check(self.part[a] == self.part[b - 1])
                z = self.x[self.ptr[a] : self.ptr[b]]
                scale = mask if k else np.ones_like(mask)
                match = np.minimum(count, np.bincount(z, minlength=len(mask))) @ scale
                den = scale[z].sum() + scale[y].sum()
                check(match == one[5 + k])
                data[u, level, k] = 2 * match / max(1, den)
            data[u, level, 3] = float(data[u, level, 0] == 1.0)
        check((data[:, :, 3] >= data[:, :, 2]).all())
        check((np.diff(data, axis=1) >= 0).all())
        for tight, loose in ((0, 1), (0, 2), (1, 3), (2, 3)):
            check((data[tight] <= data[loose]).all())
        return info, data, gaps, free, costs


def in_order(x, y):
    lo = 0
    for tok in y:
        # Exact postings search without materializing a token-by-word product.
        idx = x[lo:] == tok
        if not len(idx):
            return False
        j = int(idx.argmax())
        if not idx[j]:
            return False
        lo += j + 1
    return True


def summarize(index, question, reference):
    info, values, gaps, free, _ = index.search(question, reference)
    out = {"info": info}
    for i, name in enumerate(METHODS):
        for j, k in enumerate(WIDTHS):
            out[f"{name}_{k}"] = dict(
                zip(("f1", "novel", "em", "bag"), map(float, values[i, j]), strict=True)
            )
    for i, num in enumerate(PIECES):
        for j, k in enumerate(WIDTHS):
            paid = int(gaps[i, j])
            unpaid = int(free[i, j])
            out[f"splice_{num if num > 0 else 'any'}_{k}"] = dict(
                supplied=paid,
                free_supplied=unpaid,
                exact=int(paid == 0),
                free_exact=int(unpaid == 0),
                copied=1 - paid / info["tokens"],
                fresh_copied=1 - unpaid / max(1, info["nonquestion"])
                if info["nonquestion"]
                else 0.0,
            )
    return out

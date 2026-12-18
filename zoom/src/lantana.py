"""Exact sentence subsets, with a second renderer restricted to each visible view."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .azalea_scope import Guard
from .bluebell import WORD, paths
from .freesia import GAP
from .guten import check
from .myrtle_data import Panel

CAP = 8192
MAX = 12


@dataclass(frozen=True)
class Display:
    text: tuple
    gaps: tuple

    def __post_init__(self):
        check(len(self.gaps) == max(len(self.text) - 1, 0))
        check(all(s.strip() for s in self.text))
        check(all(g == GAP or g.isspace() for g in self.gaps))

    @property
    def size(self):
        return 1 << len(self.text)

    def render(self, mask):
        check(0 <= mask < self.size)
        items = []
        prev = -1
        for i, t in enumerate(self.text):
            if mask & (1 << i):
                if prev >= 0:
                    items.append(self.gaps[prev] if i == prev + 1 else GAP)
                items.append(t)
                prev = i
        return "".join(items)

    def restrict(self, indices):
        ix = tuple(indices)
        check(tuple(sorted(set(ix))) == ix and all(0 <= i < len(self.text) for i in ix))
        return Display(
            tuple(self.text[i] for i in ix),
            tuple(self.gaps[a] if b == a + 1 else GAP for a, b in zip(ix, ix[1:], strict=False)),
        )


def positions(mask):
    return tuple(i for i in range(int(mask).bit_length()) if (mask >> i) & 1)


def relative(mask):
    """Map a dense local enumeration to submasks of this visible set only."""
    a = [0]
    for j in positions(mask):
        a.extend([m | (1 << j) for m in a])
    return np.array(a, dtype="i")


def unpack(item):
    source = item.passage
    raw = list(WORD.finditer(source))
    guard = Guard.make([m[0] for m in raw])
    o = list(map(int, guard.bounds))
    end = len(source)
    slots = [
        (raw[a].start() if a else 0, raw[b - 1].end() if b < len(raw) else end)
        for a, b in zip(o, o[1:], strict=False)
    ]
    n = len(slots)
    check(1 <= n <= MAX)
    d = Display(
        tuple(source[a:b] for a, b in slots),
        tuple(source[b:c] for (_, b), (c, _) in zip(slots, slots[1:], strict=False)),
    )
    views = paths(item)
    codes = tuple(sum(1 << j for j in v.sections) for v in views)
    check(codes[0] == 0 and codes[-1] == d.size - 1)
    check(all((a & b) == a for a, b in zip(codes, codes[1:], strict=False)))
    for v, c in zip(views, codes, strict=True):
        check(d.render(c) == v.rendered() and positions(c) == v.sections)
    return d, codes


def catalogue(rows):
    lines, masks = zip(*(unpack(x) for x in rows), strict=True)
    m = np.array(masks, dtype="i")
    ptr = np.cumsum([0, *(d.size for d in lines)], dtype="i8")
    check(np.array_equal(m[:, -1] + 1, np.diff(ptr)))
    return lines, m, ptr


def pieces(ptr, cap=CAP):
    check(ptr[0] == 0 and (np.diff(ptr) > 0).all() and np.diff(ptr).max() <= cap)
    a = 0
    while a < len(ptr) - 1:
        b = int(np.searchsorted(ptr, ptr[a] + cap, side="right") - 1)
        check(b > a)
        yield a, b
        a = b


def all_text(d, codes):
    text = [d.render(s) for s in range(d.size)]
    for code in codes:
        visible = d.restrict(positions(code))
        for j, k in enumerate(relative(code)):
            check(visible.render(j) == text[k])
    return text


def samples(t, rows, info, base, a, b):
    """Tokenize one bounded panel. Never pool identical strings across requests."""
    lines, masks, ptr = info
    start, stop = ptr[a], ptr[b]
    indptr = [0]
    ids = []
    for i in range(a, b):
        text = all_text(lines[i], masks[i])
        enc = t.encode_batch([(s, rows[i].question) for s in text])
        check(len(enc) == len(text))
        for e in enc:
            v = e.ids
            check(3 <= len(v) <= 512 and v[0] == 1 and v[-1] == 2 and v.count(2) >= 2)
            ids.extend(v)
            indptr.append(len(ids))
        check(len(indptr) - 1 == ptr[i + 1] - start)
    n = stop - start
    p = Panel(np.array(ids, "i"), np.array(indptr, "i8"), np.arange(n, dtype="i"))
    ix = masks[a:b] + ptr[a:b, None] - start
    for h, k in zip(ix.ravel(), base.lookup[a:b].ravel(), strict=True):
        x = p.ids[p.ptr[h] : p.ptr[h + 1]]
        y = base.ids[base.ptr[k] : base.ptr[k + 1]]
        check(np.array_equal(x, y))
    return p, ix


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def receipt(p, ix, a, b):
    w = p.length
    size, count = np.unique((w + 7) // 8 * 8, return_counts=True)
    return dict(
        first=a,
        stop=b,
        n=b - a,
        rows=len(w),
        tokens=len(p.ids),
        largest=w.max(),
        batches=((count + 15) // 16).sum(),
        padded=(size * ((count + 15) // 16) * 16).sum(),
        ordered=fingerprint(p.ids, p.ptr, ix),
    )

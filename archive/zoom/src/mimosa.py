"""Unmarked, word-addressed whole-passage observations in the frozen book order."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .guten import WORD, check

HOME = CACHE / "mimosa"
KEEP = 5
LIMIT = 448
HALO = 48
CLS, SEP, UNK = 101, 102, 100


def windows(lengths, budget, halo=HALO):
    """Own every word exactly once. Repeating a neighboring word pays for it again."""
    sizes = np.asarray(lengths)
    n = len(sizes)
    check(
        n > 0
        and sizes.dtype.kind in "iu"
        and (sizes >= 1).all()
        and halo >= 0
        and budget > 2 * halo
    )
    ptr = np.cumsum(np.r_[0, sizes], dtype="i8")
    if ptr[-1] <= budget:
        yield 0, n, 0, n
        return
    cap = budget - 2 * halo
    check(sizes.max() <= cap)
    a = 0
    while a < n:
        b = int(ptr.searchsorted(ptr[a] + cap, "right") - 1)
        check(a < b <= n)
        left, right = a, b
        while left > 0 or right < n:
            start, end = ptr[a] - ptr[left], ptr[right] - ptr[b]
            room = budget - (ptr[right] - ptr[left])
            before = left > 0 and sizes[left - 1] <= room
            after = right < n and sizes[right] <= room
            if before and (not after or start <= end):
                left -= 1
            elif after:
                right += 1
            else:
                break
        check(left <= a < b <= right and ptr[right] - ptr[left] <= budget)
        yield left, right, a, b
        a = b


def pieces(text, tokenizer):
    """Preserve undivided source words and their offsets, even for ignorable characters."""
    bounds = np.array([m.span() for m in WORD.finditer(text)], "i")
    check(len(bounds) > 0)
    enc = tokenizer.encode(text, add_special_tokens=False)
    offsets = np.asarray(enc.offsets, dtype="i").reshape(-1, 2)
    owners = bounds[:, 1].searchsorted(offsets[:, 0], "right")
    check((owners < len(bounds)).all() and (np.diff(owners) >= 0).all())
    check((offsets[:, 0] < offsets[:, 1]).all() and (offsets[:, 0] >= bounds[owners, 0]).all())
    check((offsets[:, 1] <= bounds[owners, 1]).all())
    n = np.bincount(owners, minlength=len(bounds))
    missing = n == 0
    ptr = np.r_[0, np.cumsum(np.maximum(n, 1))]
    ids = np.full(ptr[-1], UNK, "i")
    genuine = np.ones(len(ids), bool)
    genuine[ptr[:-1][missing]] = False
    ids[genuine] = enc.ids
    return bounds, ptr, ids, genuine


def fuse(question, ids):
    prefix = np.asarray([CLS, *question, SEP], "i")
    tokens = np.r_[prefix, ids, SEP].astype("i")
    types = np.zeros_like(tokens)
    types[len(prefix) :] = 1
    return tokens, types


def encode(question, text, tokenizer, source, position):
    q = tokenizer.encode(question, add_special_tokens=False).ids
    check(0 < len(q) < LIMIT - 2 * HALO - 3)
    bounds, ptr, ids, genuine = pieces(text, tokenizer)
    count = 0
    for a, b, u, v in windows(np.diff(ptr), LIMIT - len(q) - 3):
        part = text[bounds[a, 0] : bounds[b - 1, 1]]
        body = ids[ptr[a] : ptr[b]]
        rows, seg = fuse(q, body)
        raw = tokenizer.encode(question, part, add_special_tokens=True)
        valid = np.r_[np.ones(len(q) + 2, bool), genuine[ptr[a] : ptr[b]], True]
        check(np.array_equal(rows[valid], raw.ids) and np.array_equal(seg[valid], raw.type_ids))
        start = ptr[u:v] - ptr[a] + len(q) + 2
        stop = ptr[u + 1 : v + 1] - ptr[a] + len(q) + 1
        check(count == u and len(rows) <= LIMIT and np.all(start <= stop))
        count = v
        yield (
            (
                position,
                source + a,
                source + b,
                source + u,
                source + v,
                len(q) + 2,
                int((~valid).sum()),
                int((~genuine[ptr[u] : ptr[v]]).sum()),
            ),
            rows,
            np.column_stack([start, stop]),
        )
    check(count == len(bounds))


@dataclass
class Batch:
    index: np.ndarray
    meta: np.ndarray
    ptr: np.ndarray
    words: np.ndarray
    ids: np.ndarray
    positions: np.ndarray

    @property
    def size(self):
        return np.diff(self.ptr)

    def verify(self):
        n = len(self.meta)
        check(
            self.index.shape == (30, KEEP)
            and (np.diff(np.sort(self.index, axis=1), axis=1) > 0).all()
        )
        check(
            self.meta.shape == (n, 8)
            and n >= 30 * KEEP
            and self.positions.shape == (self.words[-1], 2)
        )
        check(self.ptr.shape == self.words.shape == (n + 1,) and self.ptr[0] == self.words[0] == 0)
        check(self.size.min() >= 5 and self.size.max() <= LIMIT and self.ptr[-1] == len(self.ids))
        check((self.ids > 0).all() and (self.ids < 30522).all())
        check((self.ids[self.ptr[:-1]] == CLS).all() and (self.ids[self.ptr[1:] - 1] == SEP).all())
        i, a, b, u, v, q, lost, unknown = self.meta.T
        check(np.array_equal(np.unique(i), np.arange(30 * KEEP)) and (np.diff(i) >= 0).all())
        check((a <= u).all() and (u < v).all() and (v <= b).all() and (q >= 3).all())
        check((self.ids[self.ptr[:-1] + q - 1] == SEP).all())
        check((lost >= unknown).all() and (unknown >= 0).all())
        check(np.array_equal(np.diff(self.words), v - u))
        more = np.diff(i) == 0
        check(np.array_equal(v[:-1][more], u[1:][more]))
        check(np.array_equal(q[:-1][more], q[1:][more]))
        check(np.array_equal(a[np.r_[True, ~more]], u[np.r_[True, ~more]]))
        check(np.array_equal(b[np.r_[~more, True]], v[np.r_[~more, True]]))
        w = self.positions
        check((w[:, 0] >= np.repeat(q, v - u)).all() and (w[:, 0] <= w[:, 1]).all())
        check((w[:, 1] < np.repeat(self.size - 1, v - u)).all())
        keep = np.ones(len(w), bool)
        keep[self.words[:-1]] = False
        check(np.array_equal(w[1:, 0][keep[1:]], w[:-1, 1][keep[1:]] + 1))
        return self

    def inputs(self, selected, width):
        chosen = np.asarray(selected)
        check(chosen.ndim == 1 and chosen.dtype.kind in "iu" and len(chosen) > 0)
        check(
            chosen.min() >= 0
            and chosen.max() < len(self.meta)
            and self.size[chosen].max() <= width <= LIMIT
        )
        col = np.arange(width)
        keep = col[None, :] < self.size[chosen, None]
        at = self.ptr[chosen, None] + col
        x = self.ids[np.where(keep, at, 0)].astype("i")
        x[~keep] = 0
        t = ((col[None, :] >= self.meta[chosen, 5, None]) & keep).astype("i")
        return x, t

    def stats(self):
        return dict(
            windows=len(self.meta),
            words=len(self.positions),
            repeat=int((self.meta[:, 2] - self.meta[:, 1]).sum() - len(self.positions)),
            query=int((self.meta[:, 5] - 2).sum()),
            active=len(self.ids),
            longest=self.size.max(),
            unknown=self.meta[:, 7].sum(),
            all_unknown=self.meta[:, 6].sum(),
        )


def build(book, index, tokenizer):
    boundaries = book.breaks()
    rows = []
    for i, chunk in enumerate(index.ravel()):
        rows.extend(
            encode(book.questions[i // KEEP], book.chunks[chunk], tokenizer, boundaries[chunk], i)
        )
    meta, calls, where = zip(*rows, strict=True)
    data = Batch(
        index.astype("i"),
        np.array(meta, "i"),
        np.r_[0, np.cumsum(list(map(len, calls)))],
        np.r_[0, np.cumsum(list(map(len, where)))],
        np.concatenate(calls).astype("u2"),
        np.vstack(where).astype("i2"),
    ).verify()
    check(len(data.positions) == np.diff(boundaries)[index].sum())
    return data


def path(book):
    return HOME / f"{int(book)}-inputs.npz"

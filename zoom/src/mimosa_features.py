"""Features at the original 1-word resolution. No test questions serve as neighbors."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .azalea_scope import Guard
from .guten import Shelf, check
from .mimosa import KEEP
from .mimosa_teach import P, slices

WIDTH = 224
STRIP = re.compile(r"[\W_]+", re.UNICODE)
CLOSE = re.compile("[”’.,;:?!»]$")
OPEN = re.compile("^[\"“‘'»«—]")
QUOTES = re.compile('["“”«»]')
SCALE = (5, 23)
RANK = ("bm25", "dense", "field", "dual", "cross", "modern", "whole", "margin", "all")


def prior(size=WIDTH):
    n = np.arange(1, size + 1)
    t = np.log(n / 24)
    centers = np.linspace(-3.2, 2.4, 15)
    basis = np.column_stack((t, t**2, np.exp(-0.5 * ((t[:, None] - centers) / 0.4) ** 2)))
    return -0.5 * (t / 0.85) ** 2, basis


def count_intervals(ptr, width=WIDTH):
    n = np.diff(ptr.astype(np.int64))
    k = np.minimum(width, n)
    return k * (2 * n - k + 1) // 2


def labels(ptr, choices, h):
    """Map the *training* label table to a concatenated interval table."""
    a = np.asarray(choices)
    check(a.ndim == 2 and a.shape[1] == 5 and a.dtype.kind in "iu" and h in (0, 1))
    i, j, l0, l1 = a[a[:, 0] == h, 1:].T
    check((j >= 0).all() and (j < len(ptr) - 1).all() and np.array_equal(i, j // KEEP))
    check((l0 >= 0).all() and (l0 < l1).all() and (l1 <= np.diff(ptr)[j]).all())
    keep = l1 - l0 <= WIDTH
    return np.column_stack((j, l0 + ptr[j], l1 + ptr[j]))[keep].astype("i"), int((~keep).sum())


def directional(x, ptr):
    """Backward and forward differences, then distinct neighboring means by direction."""
    n = np.diff(ptr)
    left = np.repeat(ptr[:-1], n)
    right = np.repeat(ptr[1:], n)
    i = np.arange(len(x))
    check(left.shape == i.shape and x.ndim == 2)
    # Each passage has its own zero. Earlier questions cannot influence rounding here.
    gap = np.repeat(np.arange(len(n)), n)
    pref = np.zeros((len(x) + len(n), x.shape[1]), dtype=np.float64)
    for k, (u, v) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        np.cumsum(x[u:v], axis=0, dtype=np.float64, out=pref[k + u + 1 : k + v + 1])
    yield x - x[np.maximum(left, i - 1)]
    yield x[np.minimum(right - 1, i + 1)] - x
    for d in SCALE:
        a = np.maximum(left, i - d)
        b = np.minimum(right, i + d + 1)
        yield ((pref[gap + i] - pref[gap + a]) / np.maximum(1, i - a)[:, None]).astype("f")
        yield ((pref[gap + b] - pref[gap + i + 1]) / np.maximum(1, b - i - 1)[:, None]).astype("f")


def order(data, ranks, names):
    """Reranking features for the five admitted documents, never their answer labels."""
    k = [list(names).index(s) for s in RANK]
    check(np.array_equal(ranks[:, k[-1], :KEEP], data.index))
    f = ranks[:, k, None, :] == data.index[:, None, :, None]
    check((f.sum(-1) <= 1).all())
    return np.where(f.any(-1), 1 / (1 + f.argmax(-1)), 0).transpose(0, 2, 1).reshape(-1, len(k))


def norm(word):
    return STRIP.sub("", word.casefold())


@dataclass
class Source:
    id: int
    ptr: np.ndarray
    anchor: np.ndarray
    point: np.ndarray
    match: np.ndarray
    passage: np.ndarray

    @classmethod
    def from_book(cls, book_id, book, data, ranks, names):
        shelf = Shelf.build(book.chunks)
        ptr, start = slices(data)
        ids = data.index.ravel()
        check(np.array_equal(shelf.ptr[ids], start))
        length = np.diff(ptr)
        check(np.array_equal(np.diff(shelf.ptr)[ids], length))
        q = [{norm(w) for w in text.split()} - {""} for text in book.questions]
        check(len(q) * KEEP == len(start))
        raw = [w for s in book.chunks for w in s.split()]
        cue = Guard.make(raw)
        words = [norm(w) for w in raw]
        counts = Counter(words)
        salience = {w: np.log((len(words) + 1) / (1 + c)) if w else 0 for w, c in counts.items()}
        pos = np.arange(ptr[-1]) - np.repeat(ptr[:-1], length)
        ix = pos + np.repeat(start, length)
        sid = cue.sentence[ix]
        before = ix - cue.bounds[sid]
        after = cue.bounds[sid + 1] - ix - 1
        check((before >= 0).all() and (after >= 0).all())
        flags = np.asarray(
            [
                (
                    np.log1p(len(w)),
                    int(w[:1].isupper()),
                    int(w.isupper()),
                    int(w.isdigit()),
                    int(w.endswith((".", "!", "?", "…"))),
                    int(bool(CLOSE.search(w))),
                    int(bool(OPEN.search(w))),
                    int(bool(QUOTES.search(w))),
                    int(w.endswith((",", ";", ":"))),
                    salience[key],
                )
                for w, key in zip(raw, words, strict=True)
            ],
            dtype="f",
        )[ix]
        hit = np.fromiter(
            (
                words[i] in q[g]
                for i, g in zip(ix, np.repeat(np.arange(len(q)), np.diff(ptr[::KEEP])), strict=True)
            ),
            dtype="f",
            count=len(ix),
        )
        match = flags[:, -1] * hit
        last = np.repeat(length, length) - pos - 1
        point = np.column_stack(
            (
                flags,
                hit,
                match,
                np.log1p(before),
                np.log1p(after),
                before == 0,
                after == 0,
                before / (before + after + 1),
                cue.cue[ix],
                cue.blocked[sid],
                np.log1p(pos),
                np.log1p(last),
                pos / (pos + last + 1),
                pos == 0,
                last == 0,
            )
        ).astype("f")
        passage = np.column_stack(
            (
                order(data, ranks, names),
                np.log(length),
                np.add.reduceat(hit, ptr[:-1]) / length,
                np.add.reduceat(match, ptr[:-1]) / np.sqrt(length),
                np.maximum.reduceat(match, ptr[:-1]),
            )
        ).astype("f")
        return cls(book_id, ptr, start, point, match, passage)

    def inputs(self, states, h):
        check(states.shape == (self.ptr[-1], 6 * P + 2) and h in (0, 1))
        field = states[:, :-2].reshape(-1, 3, 2, P)[:, :, h, :].astype("f")
        qa = states[:, -2:].astype("f")
        # Broad cues plus sharper responses at the last layer.
        smooth = np.column_stack(
            (field.mean(1)[:, [0, 1, 2, 3, -1]], field[:, -1, 2], qa, self.match)
        )
        x = np.column_stack(
            (field.reshape(len(field), -1), qa, self.point, *directional(smooth, self.ptr))
        )
        off = self.ptr[:-1]
        z = np.column_stack(
            (
                self.passage,
                np.maximum.reduceat(smooth, off, axis=0),
                np.add.reduceat(smooth, off, axis=0) / np.diff(self.ptr)[:, None],
            )
        )
        return Record(self.id, self.ptr, self.anchor, x.astype("f"), z.astype("f")).check()


@dataclass
class Record:
    id: int
    ptr: np.ndarray
    anchor: np.ndarray
    x: np.ndarray
    z: np.ndarray

    def check(self):
        check(self.ptr[0] == 0 and np.all(np.diff(self.ptr) > 0) and len(self.z) % KEEP == 0)
        check(
            self.ptr[-1] == len(self.x) and len(self.ptr) == 1 + len(self.z) == 1 + len(self.anchor)
        )
        check(
            self.x.ndim == self.z.ndim == 2
            and np.isfinite(self.x).all()
            and np.isfinite(self.z).all()
        )
        return self

    def normalize(self, stats):
        for name in ("x", "z"):
            x = getattr(self, name)
            x -= stats[name + "_mean"]
            x /= stats[name + "_std"]
            np.clip(x, -6, 6, out=x)
        return self.check()


def statistics(records):
    out = {}
    for name in ("x", "z"):
        arr = [getattr(t, name) for t in records]
        n = sum(map(len, arr))
        avg = sum(np.sum(a, axis=0, dtype=float) for a in arr) / n
        var = sum(np.square(a - avg).sum(0) for a in arr) / n
        out[name + "_mean"] = avg.astype("f")
        out[name + "_std"] = np.maximum(1e-6, np.sqrt(var)).astype("f")
    return out

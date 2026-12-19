"""Conditional distribution of plausible evidence extents within one candidate core.

Only the book is needed to prepare the positions. Query word hits and paid replies
affect the probabilities later. All coordinates refer to the unmodified book.
"""

from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, WORD, check
from .guten_terms import Dictionary

TRAILING = "\"')]}’”»"
HARD = frozenset(".!?…")
SOFT = frozenset(":;—–")
CUTS = ("syntax", "reply", "blind")
CAP = max(WIDTHS)


def punctuation(text):
    raw = text.rstrip(TRAILING)
    token = raw[-1:] or text[-1:]
    return 3 if token in HARD else 2 if token in SOFT else 1 if token == "," else 0


def breaks(shelf):
    hits = np.fromiter(
        (punctuation(w.group()) for page in shelf.chunks for w in WORD.finditer(page)),
        "i1",
        count=shelf.n,
    )
    levels = np.r_[np.int8(4), hits]
    levels[shelf.ptr] = 4
    return levels


def expand(size):
    check(size.ndim == 1 and size.dtype.kind in "iu" and (size >= 0).all())
    start = np.cumsum(size, dtype="i8") - size
    index = np.repeat(np.arange(len(size)), size)
    return index, np.arange(len(index)) - start[index]


@dataclass(frozen=True)
class Library:
    spans: np.ndarray
    ptr: np.ndarray
    levels: np.ndarray
    hard: np.ndarray
    soft: np.ndarray

    @classmethod
    def build(cls, shelf):
        levels = breaks(shelf)
        pos = np.flatnonzero(levels)
        end = pos[1:]
        beginning = shelf.ptr[shelf.ptr.searchsorted(end - 1, "right") - 1]
        cut = pos.searchsorted(np.maximum(end - CAP, beginning))
        size = 1 + np.arange(len(end)) - cut
        group, local = expand(size)
        a, b = pos[cut[group] + local], end[group]
        middle = (a + b - 1) // 2
        core = shelf.right.searchsorted(middle, "right")
        check(
            ((shelf.ptr[shelf.parent[core]] <= a) & (b <= shelf.ptr[shelf.parent[core] + 1])).all()
        )
        # Keep a fall-back even for a long sentence without any punctuation.
        a = np.r_[a, shelf.left]
        b = np.r_[b, shelf.right]
        core = np.r_[core, np.arange(len(shelf.left))]
        order = np.lexsort((b, a, core))
        a, b, core = a[order], b[order], core[order]
        mask = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
        a, b, core = a[mask], b[mask], core[mask]
        ptr = np.r_[0, np.cumsum(np.bincount(core))].astype("i4")
        check(len(ptr) == len(shelf.left) + 1 and (np.diff(ptr) > 0).all())
        check(((0 <= a) & (a < b) & (b - a <= CAP) & (b <= shelf.n)).all())
        return cls(
            np.column_stack((a, b)).astype("i4"),
            ptr,
            levels,
            (levels >= 3).cumsum(dtype="i4"),
            (levels > 0).cumsum(dtype="i4"),
        )

    def sample(self, ids):
        check(ids.ndim == 1 and np.all((0 <= ids) & (ids + 1 < len(self.ptr))))
        sizes = self.ptr[ids + 1] - self.ptr[ids]
        groups, slot = expand(sizes)
        return groups, self.spans[self.ptr[ids][groups] + slot], sizes

    @property
    def bytes(self):
        return sum(x.nbytes for x in vars(self).values())


def clue_weights(phrases, question, rank):
    # A separate query has no effect on normalization or membership.
    a, b = phrases.T
    result = np.zeros((len(a), 5), "d")
    args = rank.inputs(question)
    _, ptr, words, weights = args
    for j, w in enumerate(weights):
        addr = words[ptr[j] : ptr[j + 1]]
        counts = addr.searchsorted(b) - addr.searchsorted(a)
        result[:, 0] += counts
        hit = counts > 0
        result[:, 1] += hit
        result[:, 2] += w * hit
        result[:, 3] += w * counts
        result[:, 4] = np.maximum(result[:, 4], w * hit)
    return result


@dataclass(frozen=True)
class Clauses:
    spans: np.ndarray
    groups: np.ndarray
    sizes: np.ndarray
    names: tuple[str, ...]
    x: np.ndarray

    def inside(self, value):
        check(value.shape == (len(self.sizes), 2))
        d = np.abs(self.spans - value[self.groups]).sum(1)
        return d

    def probability(self, logits):
        z = np.asarray(logits, dtype="d")
        check(z.shape == (len(self.groups),) and np.isfinite(z).all())
        i = np.r_[0, np.cumsum(self.sizes[:-1])]
        v = np.exp(z - np.maximum.reduceat(z, i)[self.groups])
        return v / np.add.reduceat(v, i)[self.groups]

    def short(self, amount, top):
        """Mask all but the highest mass levels. Then renormalize within each core."""
        check(
            amount.shape == (len(self.groups),)
            and np.isfinite(amount).all()
            and (amount >= 0).all()
        )
        check(top >= 1)
        p = np.lexsort((-amount, self.groups))
        _, local = expand(self.sizes)
        j = p[local < top]
        groups = self.groups[j]
        val = amount[j]
        total = np.bincount(groups, weights=val, minlength=len(self.sizes))
        check((total > 0).all())
        return j, groups, val / total[groups], total


def inputs(shelf):
    return Library.build(shelf), Dictionary.build(shelf)


def describe(library, dictionary, questions, data, rows, cols, kind):
    """rows and cols explicitly specify every candidate used for this calculation."""
    check(kind in CUTS and rows.ndim == 1 and len(rows) > 0 and rows.shape == cols.shape)
    check((rows >= 0).all() and (rows < len(questions)).all() and (np.diff(rows) >= 0).all())
    check((cols >= 0).all() and (cols < data["ids"].shape[1]).all())
    cores = data["ids"][rows, cols]
    g, p, sizes = library.sample(cores)
    a, b = p.T
    first = library.levels[a]
    last = library.levels[b]
    width = b - a
    hard = library.hard[b - 1] - library.hard[a]
    soft = library.soft[b - 1] - library.soft[a]
    x = {}

    def add(name, v):
        check(name not in x)
        x[name] = v

    def fetch(k):
        return data[k][rows, cols][g]

    for name, val in (("begin", first), ("end", last)):
        add(name, val)
        add(name + "_hard", val >= 3)
        add(name + "_break", val == 4)
        add(name + "_clause", val >= 2)
    add("length", width)
    add("small", np.maximum(0, 12 - width))
    add("long", np.maximum(0, width - 48))
    add("hard", hard)
    add("soft", soft)
    add("density", soft / width)
    mid = (a + b - 1) * 0.5
    add("margin", np.minimum(a - fetch("start"), fetch("stop") - b))
    add("offset", mid - 0.5 * (fetch("left") + fetch("right") - 1))
    add("balance", np.abs(x["offset"]))
    check(((mid >= fetch("left")) & (mid < fetch("right"))).all())
    split = np.r_[0, np.flatnonzero(np.diff(rows[g])) + 1, len(g)]
    matches = np.concatenate(
        [
            clue_weights(p[i:j], questions[rows[g[i]]], dictionary)
            for i, j in zip(split[:-1], split[1:], strict=True)
        ]
    )
    for name, h in zip(
        ("words", "distinct", "weighted", "all", "peakweight"), matches.T, strict=True
    ):
        add(name, h)
        if name != "peakweight":
            add(name + "_per", h / np.sqrt(5 + width))
    if kind != "blind":
        for name in ("peak", "locus"):
            term = fetch(name)
            add(name + "_inside", (term >= a) & (term < b))
            add(name + "_delta", np.abs(mid - term))
            add(name + "_past", np.maximum(0, a - term))
            add(name + "_prior", np.maximum(0, term - b + 1))
    if kind in ("reply", "blind"):
        u, v = fetch("coords")[:, :2].T
        mid_ans = (u + v - 1) * 0.5
        add("answer_inside", (a <= u) & (v <= b))
        add("answer_start", u - a)
        add("answer_end", b - v)
        add("center_error", np.abs(mid - mid_ans))
        add("center_scaled", np.abs(mid - mid_ans) / width)
        add("margin_paid", fetch("reply_margin"))
        add("inside_confidence", x["answer_inside"] * np.clip(x["margin_paid"], -8, 8))
        add("edge_distance", np.minimum(u - a, b - v))
        add("proximity", np.abs(mid - mid_ans) / np.sqrt(width))
        starts = fetch("starts")
        start, stop, mass = np.moveaxis(starts, 2, 0)
        within = (a[:, None] <= start) & (stop <= b[:, None])
        add("inside_mass", (mass * within).sum(1))
        add("inside_density", x["inside_mass"] / np.sqrt(width))
        add("starts", ((a[:, None] <= start) & (start < b[:, None])).sum(1))
    matrix = np.column_stack(list(x.values())).astype("f")
    check(np.isfinite(matrix).all() and matrix.shape == (len(p), len(x)))
    return Clauses(p, g, sizes, tuple(x), matrix)


def all_cells(shape):
    a, b = np.indices(shape)
    return a.ravel(), b.ravel()

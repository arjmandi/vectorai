"""Translate a sentence-pruner output to exact character and guarded word positions."""

from dataclasses import dataclass

import numpy as np

from .azalea_scope import Guard
from .guten import Shelf
from .scope_pair import check
from .xp_budget import SIGNALS, gains, recheck, select
from .xp_model import THRESHOLDS, posterior

NATIVE_FIELDS = (
    "words",
    "cut_words",
    "sentences",
    "partial",
    "broken",
    "closed_words",
    "outside",
    "empty",
)


@dataclass(frozen=True)
class Page:
    text: Shelf
    guard: Guard
    characters: np.ndarray

    @classmethod
    def from_text(cls, texts):
        s = Shelf.build(list(texts))
        g = Guard.from_shelf(s)
        nums = np.add.reduceat((s.end - s.begin).astype("i8"), g.bounds[:-1])
        check((nums > 0).all())
        return cls(s, g, nums)


@dataclass(frozen=True)
class Measurements:
    rank: np.ndarray
    positions: np.ndarray
    features: np.ndarray
    ptr: np.ndarray

    def get(self, i):
        sl = slice(*self.ptr[i : i + 2])
        return self.positions[sl], self.features[sl]


def measure(a, rank, tokens, prob=None):
    check(tokens.shape == (len(a.ids), 2) and rank.shape == (a.n,))
    if prob is None:
        prob = posterior(tokens)
    check(prob.shape == (len(tokens),) and prob.dtype == np.float32)
    check(
        np.isfinite(rank).all()
        and np.isfinite(prob).all()
        and (prob >= 0).all()
        and (prob <= 1).all()
    )
    p = prob.astype("d")
    # Apply float32 comparisons as in the released pre-rounding token masks.
    cols = np.column_stack([p, *[prob > np.float32(t) for t in THRESHOLDS]])
    # Each input ends in a separator, so every content end is a valid index in reduceat.
    x = np.add.reduceat(cols, a.spans[:, 2:].ravel(), axis=0)[::2]
    means = x / (a.spans[:, 3] - a.spans[:, 2])[:, None]
    signals = np.column_stack((means, means[:, 1:] > np.array(THRESHOLDS)))
    check((signals >= 0).all() and (signals <= 1).all())
    ptr = np.r_[a.starts[:-1][np.r_[True, np.diff(a.doc) > 0]], a.starts[-1]]
    check(len(ptr) == a.n + 1)
    return Measurements(rank, a.spans[:, :2], signals, ptr)


def native(text, segments, bits):
    """Character intervals before projection to the project's word and sentence boundaries."""
    spans = []
    for i in np.flatnonzero(bits):
        x, y = map(int, segments[i])
        if spans and not text[spans[-1][1] : x].strip():
            spans[-1] = (spans[-1][0], y)
        else:
            spans.append((x, y))
    return spans


def letters(text, starts, ends, spans, features):
    check(spans.shape == (len(features), 2) and features.shape[1] == len(SIGNALS))
    check(spans[0, 0] >= 0 and spans[-1, 1] <= len(text) and (spans[:, 0] < spans[:, 1]).all())
    check((spans[:-1, 1] <= spans[1:, 0]).all())
    check(len(starts) == len(ends) and starts[0] >= 0 and ends[-1] <= len(text))
    check((starts < ends).all() and (starts[1:] >= ends[:-1]).all())
    check((features >= 0).all() and (features <= 1).all())
    x = np.zeros((len(text) + 1, len(SIGNALS)))
    for (a, b), scores in zip(spans, features, strict=True):
        x[a:b] = scores
    return np.add.reduceat(x, np.column_stack((starts, ends)).ravel(), axis=0)[::2]


def geometry(page, docs, values, base):
    s, g = page.text, page.guard
    m = len(docs)
    blocks = []
    for di in docs:
        a, b = s.ptr[di : di + 2]
        blocks.append(np.arange(g.sentence[a], g.sentence[b - 1] + 1))
    # Prefer the earliest supplied document, and then its physical order, for ties.
    raw = np.concatenate(blocks)
    flat, first_idx = np.unique(raw, return_index=True)
    order = np.argsort(first_idx)
    units = flat[order]
    first = np.repeat(np.arange(m), list(map(len, blocks)))[first_idx[order]]
    n = len(units)
    cuts = np.column_stack((g.bounds[units], g.bounds[units + 1]))
    lengths = (cuts[:, 1] - cuts[:, 0]).astype("i8")
    chars = page.characters[units]
    sums = np.zeros((m, n, len(SIGNALS)))
    observed = np.zeros(n, dtype=int)
    raw_views = []
    words = np.zeros(2, dtype=int)
    cut = np.zeros(2, dtype=int)
    for k, j in enumerate(docs):
        text = s.chunks[j]
        a, b = s.ptr[j : j + 2]
        cell = g.sentence[a:b]
        starts = np.r_[0, np.flatnonzero(np.diff(cell)) + 1]
        here = cell[starts]
        check(np.array_equal(here, blocks[k]))
        dest = np.argsort(order)[np.searchsorted(flat, here)]
        check(np.array_equal(units[dest], here))
        spans, feat = values.get(base + k)
        amount = letters(text, s.begin[a:b], s.end[a:b], spans, feat)
        counts = amount[:, -2:]
        size = (s.end[a:b] - s.begin[a:b])[:, None]
        check((counts >= 0).all() and (counts <= size).all())
        words += (counts > 0).sum(axis=0)
        cut += ((counts > 0) & (counts < size)).sum(axis=0)
        for t in range(2):
            raw_views.extend((t, k, u, v) for u, v in native(text, spans, feat[:, 3 + t] > 0))
        sums[k, dest] = np.add.reduceat(amount, starts, axis=0)
        observed[dest] += np.diff(np.r_[starts, b - a])
    outside = lengths - observed
    check((outside >= 0).all() and (observed > 0).all())
    check(observed.sum() == sum(s.ptr[j + 1] - s.ptr[j] for j in docs))
    all_counts = sums.sum(0)[:, -2:].T
    touched = all_counts > 0
    partial = touched & (all_counts < chars)
    check((all_counts <= chars).all())
    native_audit = np.column_stack(
        (
            words,
            cut,
            touched.sum(1),
            partial.sum(1),
            (partial & g.blocked[units]).sum(1),
            touched @ lengths,
            touched @ outside,
            words == 0,
        )
    )
    check(native_audit.shape == (2, len(NATIVE_FIELDS)))
    check((words <= touched @ lengths).all() and (cut <= words).all())
    ranked = values.rank[base : base + m]
    x = gains(sums / chars[None, :, None], lengths, ranked, first, m == 5)
    return cuts, outside, touched, native_audit, np.asarray(raw_views, "i8").reshape(-1, 4), x


def place(page, item, values, base, check_dp=False):
    check(all(page.text.chunks[i] == t for i, t in zip(item.addresses, item.texts, strict=True)))
    cuts, extra, touched, audit, visible, x = geometry(page, item.addresses, values, base)
    lengths = (cuts[:, 1] - cuts[:, 0]).astype(np.int64)
    answer = select(lengths, x)
    if check_dp:
        recheck(lengths, x, answer)
    if len(item.texts) == 1:
        check(not extra.any() and lengths.sum() <= 224 and len(lengths) <= 12)
        full = (x > 0).all(1)
        check(answer[:, 2].all(1)[np.tile(full, 2)].all())
    return cuts, extra, answer, touched, audit, visible

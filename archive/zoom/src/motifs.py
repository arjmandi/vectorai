"""Proposal of hidden common terms from one book and a single retrieval result.

The returned numerical features have no word IDs, examples of other requests or
cross-book lookup. Dictionary positions are only used to recover incidence.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .connections import Dictionary, words

SIZE = 96
TOP = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def order(v):
    return np.argsort(-v, kind="stable")


def ranks(v):
    """Count of strictly better scores. Equal inputs have identical ranks."""
    return len(v) - np.searchsorted(np.sort(v), v, side="right")


def summary(logits):
    """Statistics of score strength available before the first full judgment."""
    v = np.asarray(logits, dtype="d")
    if v.ndim != 1 or len(v) < 8 or not np.isfinite(v).all():
        raise ValueError("Check prior scores")
    p = expit(v)
    q = np.sort(v)[::-1]
    h = []
    for z in TOP:
        if z <= len(q):
            h.extend([q[z - 1], q[0] - q[z - 1]])
    for a in (0.32, 0.65, 1.0):
        w = softmax(a * v)
        h.extend([(w * v).sum(), np.square(w).sum(), w.max()])
    return np.array([v.std(), v.mean(), p.sum(), (p * (1 - p)).sum(), *h], "f")


def dictionary_signals(d, periods=16):
    """Popularity and concentration. Periods measure dispersion, never position."""
    n, m = d.count.shape
    if n < 1 or m < 1 or periods < 1:
        raise ValueError("Empty dictionary")
    x = d.stats.copy()
    cap = x[:, 7]
    doc = d.df.astype("d")
    count = x[:, 2]
    base = np.array([len(t) for t in d.index])
    rank = []
    for val in (doc, count, count * cap, doc * cap**2, cap, doc * base**1.5):
        a = ranks(val)
        rank.extend([np.log1p(a), a / m])
    t = d.count.tocoo()
    bins = np.minimum(periods - 1, periods * t.row // n)
    table = np.bincount(bins * m + t.col, weights=t.data, minlength=m * periods).reshape(periods, m)
    ratio = table / count
    rank.extend([(table > 0).sum(0), table.max(0), ratio.max(0), np.square(ratio).sum(0)])
    used = d.count.copy()
    used.data.fill(1)
    sizes = np.diff(d.count.indptr)
    total = np.asarray(d.count.sum(axis=1)).ravel()
    local = d.count.multiply((1 / np.maximum(total, 1))[:, None]).tocsr()
    for val in (np.log1p(sizes), np.log1p(total)):
        rank.extend([(used.T @ val) / doc, (d.count.T @ val) / count])
    rank.extend([np.asarray(local.sum(axis=0)).ravel() / doc, local.max(axis=0).toarray().ravel()])
    return np.column_stack([x, *rank]).astype("f")


def interleave(values, size):
    """Return each of the best words of several rankings once, in round order."""
    x = np.asarray(values)
    if x.ndim != 2 or len(x) == 0 or size < 1 or size > x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid proposal scores")
    # Full stable ordering prevents platform-specific choices between tied words.
    candidates = np.argsort(-x, axis=1, kind="stable")[:, :size].T.ravel()
    _, first = np.unique(candidates, return_index=True)
    return candidates[np.sort(first)[:size]]


def clue_inputs(matrix, logits, df):
    """One row per hypothesized term. Inputs are sorted by descending prior."""
    f = np.asarray(matrix, dtype="d")
    a = f > 0
    size, width = f.shape
    if (
        len(logits) != width
        or len(df) != size
        or width < 8
        or not np.isfinite(f).all()
        or np.any(f < 0)
    ):
        raise ValueError("Check the incidence data")
    if np.any(np.diff(logits) > 0) or (np.asarray(df) <= 0).any():
        raise ValueError("Expect sorted scores and positive frequencies")
    x = np.asarray(logits, dtype="d")
    b = a.sum(1)
    observed = expit(x)
    w = observed / observed.sum() if observed.sum() > 0 else softmax(x)
    selected = np.where(a, x[None, :], x.min() - 10)
    r = np.sort(np.where(a, np.arange(width), width), axis=1)[:, :5]
    rscore = np.take_along_axis(
        np.pad(selected, ((0, 0), (0, 1)), constant_values=x.min() - 10), r, axis=1
    )
    z = [b, b / df, f.sum(1), f.max(1), np.log1p(r), rscore, rscore - x.max()]
    for k in TOP:
        if k <= width:
            c = a[:, :k].sum(1)
            z.extend([c, c / df, c / np.maximum(1, b), np.log1p(f[:, :k].sum(1))])
    for y in (w, softmax(x), softmax(x * 0.35), softmax(x * 0.7)):
        p = a * y
        s = p.sum(1)
        s2 = (p * p).sum(1)
        # Mass supported by distinct documents, to avoid one large contribution
        # standing in for agreement among several different locations.
        z.extend(
            [
                s,
                p.max(1),
                s / df,
                (a * np.sqrt(y)).sum(1) / np.sqrt(df),
                np.maximum(0, (s * s - s2) * 0.5),
                s * s / np.maximum(1e-30, s2),
                (f * y).sum(1),
                (np.sqrt(f) * y).sum(1),
            ]
        )
    return np.column_stack(z).astype("f")


@dataclass
class Material:
    dictionary: Dictionary
    features: np.ndarray

    @classmethod
    def from_text(cls, docs):
        u = Dictionary.build(docs)
        return cls(u, dictionary_signals(u))

    def search(self, question, ids, logits, size=SIZE):
        """Generate term guesses and an unshuffled paragraph-by-term incidence mask."""
        d = self.dictionary
        n, m = d.count.shape
        ids = np.asarray(ids)
        if (
            len(ids) != len(logits)
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= n).any()
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Invalid passage addresses")
        common = summary(logits)
        q = Counter(t.casefold() for t in words(question))
        pos = np.full(m, -1, dtype="i")
        count = np.zeros(m, "f")
        for i, (w, amount) in enumerate(q.items()):
            if w in d.index:
                t = d.index[w]
                pos[t] = i
                count[t] = amount
        rank = order(logits)
        x = np.asarray(logits)[rank].astype("d")
        a = d.count[ids[rank]].copy()
        a.data.fill(1)
        p = expit(x)
        y = np.column_stack([softmax(x * 0.65), softmax(x * 0.33), p, np.ones_like(p)])
        mass = a.T @ y
        df = d.df
        cap = d.stats[:, 7]
        usable = (df >= 2) & (mass[:, 3] >= 1)
        priority = np.column_stack(
            [
                mass[:, 0] * (0.5 + cap) * np.power(df, 0.28),
                mass[:, 1] * np.sqrt((0.15 + cap) / df),
                mass[:, 3] * np.square(cap) * np.sqrt(df),
                mass[:, 2] * (0.05 + count),
                (0.1 + count) * mass[:, 1] / df**0.24,
                mass[:, 1] * (1 + count) * np.sqrt(cap * df + 1),
            ]
        )
        priority[~usable] = -1
        keep = interleave(priority.T, min(m, size))
        present = usable[keep]
        qsize = max(1, len(q))
        counts = d.count[ids[rank]][:, keep].toarray().T
        columns = [
            self.features[keep],
            present,
            count[keep],
            pos[keep],
            (pos[keep] + 1) / qsize,
            np.broadcast_to(
                np.array([len(question.split()), len(q), len(question), question.count(",")]),
                (len(keep), 4),
            ),
            np.broadcast_to(common, (len(keep), len(common))),
            clue_inputs(counts, x, df[keep]),
        ]
        signals = np.column_stack(columns).astype("f")
        if not np.isfinite(signals).all():
            raise ArithmeticError("Nonfinite features")
        return keep, signals, present, (counts[:, np.argsort(rank)] > 0)


def truth(word_matrix, guesses, positions):
    """Training labels for one known, nonempty support set of distinct positions."""
    j = np.asarray(positions)
    if (
        j.ndim != 1
        or j.dtype.kind not in "iu"
        or not len(j)
        or (j < 0).any()
        or (j >= word_matrix.shape[0]).any()
        or len(np.unique(j)) != len(j)
    ):
        raise ValueError("Invalid support")
    counts = np.asarray((word_matrix[j] > 0).sum(0)).ravel()
    selected = counts[guesses]
    all_terms = (counts == len(j)) & (len(j) > 1)
    return ((selected == len(j)) & (len(j) > 1)), (selected > 1), int(all_terms.sum())

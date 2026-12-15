"""Question-specific movement through a theme and one additional word."""

from dataclasses import dataclass
from math import exp

import numpy as np
from scipy.special import expit, gammainc, softmax

from .connections import Dictionary, words
from .native import extension

METHODS = ("observed", "indicated", "unmentioned", "named")
LAYERS = 20


def coefficients(t, steps=LAYERS):
    """Unnormalized Poisson terms. The unrepresented tail is a certified error."""
    if not np.isfinite(t) or t < 0 or int(steps) != steps or not 0 <= steps <= 128:
        raise ValueError("Invalid time or number of steps")
    w = np.ones(steps + 1, dtype="d")
    w[0] = exp(-t)
    for k in range(1, len(w)):
        w[k] = w[k - 1] * t / k
    return w, float(gammainc(steps + 1, t))


@dataclass
class Jump:
    ptr: np.ndarray
    keys: np.ndarray
    other: np.ndarray
    rates: np.ndarray

    def trace(self, initial, steps=LAYERS):
        p = np.asarray(initial, dtype="d")
        if p.ndim == 1:
            p = np.broadcast_to(p[:, None], (len(p), self.rates.shape[1]))
        if p.ndim != 2 or np.any(p.sum(0) > 1 + 1e-10):
            raise ValueError("Initial distribution cannot exceed one")
        states = extension("motif_walk").solve(
            self.ptr, self.keys, self.other, self.rates, p, steps
        )
        if not np.isfinite(states).all() or (np.diff(states.sum(1), axis=0) > 1e-8).any():
            raise ArithmeticError("Jump probabilities failed to conserve mass")
        return states

    def dense(self, mode):
        """Independent reference for tests. The last row is the absorbing state."""
        n = len(self.ptr) - 1
        table = np.zeros((n + 1, n + 1), "d")
        for i in range(n):
            for e in range(self.ptr[i], self.ptr[i + 1]):
                for j in range(n):
                    if i != j and self.keys[e] in self.keys[self.ptr[j] : self.ptr[j + 1]]:
                        table[j, i] += self.rates[e, mode]
        table[-1] = 1 - table.sum(0)
        return table


def weighted(matrix, counts, frequency, names, query, size):
    """One local transfer factor for each allowed word in each chosen paragraph.

    counts is the number of paragraphs in the *unrestricted* theme containing
    each potential second clue, even if some are outside the 512 candidates.
    """
    if (
        not matrix.has_canonical_format
        or not np.isfinite(matrix.data).all()
        or (matrix.data <= 0).any()
    ):
        raise ValueError("A word must have a unique positive entry")
    h = matrix.shape[1]
    if any(v.shape != (h,) for v in (counts, frequency, names, query)):
        raise ValueError("All vocabulary arrays must share a dictionary")
    if (counts < 0).any() or (counts > size).any() or (frequency < counts).any():
        raise ValueError("Inconsistent document frequency")
    sel = (counts >= 2) & (counts < size)
    flags = sel[matrix.indices]
    idx = matrix.indices[flags]
    key, small = np.unique(idx, return_inverse=True)
    locs = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))[flags]
    ptr = np.r_[0, np.bincount(locs, minlength=matrix.shape[0]).cumsum()].astype("i")
    if np.any(np.bincount(matrix.indices, minlength=h) > counts):
        raise ValueError("Full frequency does not cover observed frequencies")
    degree = counts[key].astype("i") - 1
    tf = matrix.data[flags].astype("d")
    cap = names[idx]
    present = query[idx].astype("d")
    uncond = frequency[idx]
    cond = counts[idx]
    local = np.log1p(tf)
    scale = np.sqrt(size / cond)
    scores = np.column_stack(
        [
            local,
            local * scale * (0.01 + present),
            local * scale * (1 - 0.99 * present) / np.sqrt(uncond),
            local * (0.03 + cap * cap) * np.sqrt(cond),
        ]
    )
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid transition weights")
    totals = np.zeros((matrix.shape[0], len(METHODS)), "d")
    for k in range(len(METHODS)):
        totals[:, k] = np.bincount(locs, weights=scores[:, k], minlength=matrix.shape[0])
    rates = scores / (totals[locs] * degree[small, None]) if len(tf) else scores
    return Jump(ptr, small.astype("i"), degree, rates)


class Network:
    def __init__(self, docs):
        self.book = Dictionary.build(docs)
        self.term = self.book.count.tocsc()
        self.df = self.book.df
        self.roots = {}

    def theme(self, key):
        """Number of eligible locations per secondary term, cached within a title."""
        if key is None:
            return self.df, self.term.shape[0]
        if key not in self.roots:
            rows = self.term.indices[self.term.indptr[key] : self.term.indptr[key + 1]]
            kinds = self.book.count[rows].indices
            keys, num = np.unique(kinds, return_counts=True)
            self.roots[key] = (keys, num.astype("i"), len(rows))
        keys, num, m = self.roots[key]
        a = np.zeros_like(self.df)
        a[keys] = num
        return a, m

    def walk(self, ids, prior, match, term, common, present, question, top=4, steps=LAYERS):
        """Return full transition traces for the free, top and mixed themes."""
        if (
            len(ids) != len(prior)
            or match.shape != (len(term), len(ids))
            or len(common) != len(term)
            or len(present) != len(term)
            or len(set(ids)) != len(ids)
            or not np.isfinite(prior).all()
            or np.any(ids < 0)
            or np.any(ids >= self.term.shape[0])
            or not np.isfinite(common).all()
            or top < 1
        ):
            raise ValueError("Invalid request")
        q = np.zeros(len(self.df), bool)
        for t in words(question):
            if t.casefold() in self.book.index:
                q[self.book.index[t.casefold()]] = True
        indices = np.argsort(-common, kind="stable")
        roots = indices[present[indices]][:top]
        weights = softmax(common[roots].astype("d")) if len(roots) else []
        out = np.zeros((3, steps + 1, len(ids), len(METHODS)), "d")
        cost = 0
        for i in range(-1, len(roots)):
            if i >= 0:
                root = int(term[roots[i]])
                loc = np.flatnonzero(match[roots[i]])
            else:
                root = None
                loc = np.arange(len(ids))
            if not len(loc):
                continue
            bag = self.book.count[ids[loc]]
            if root is not None and bag[:, root].nnz != len(loc):
                raise ValueError("Theme word is absent")
            n, m = self.theme(root)
            a = weighted(bag, n, self.df, self.book.stats[:, 7], q, m)
            cost += len(a.keys)
            init = softmax(-np.logaddexp(0, -prior[loc].astype("d")))
            trace = a.trace(init, steps)
            if i < 0:
                out[0] = trace
            else:
                if i == 0:
                    out[1][:, loc] = trace
                out[2][:, loc] += weights[i] * trace
        return out, cost


def spread(trace, times=(1.0, 3.0)):
    """Discounting is across jump counts, never across returned paragraphs."""
    if trace.ndim != 4 or trace.shape[1] < 2:
        raise ValueError("Trace must include the first transition")
    coeff = np.stack([coefficients(t, trace.shape[1] - 1)[0] for t in times])
    return np.einsum("sr,urmv->usmv", coeff, trace, optimize=True)


def displays(trace):
    """Material visible at zero, one jump, the differential solution and matched steps."""
    s = spread(trace)
    # Subtract the initial condition for the two cumulative arrivals.
    # This preserves all information given initial mass and aids scoring small values.
    source = trace[:, :1]
    arrivals = np.maximum(0, s - source * np.exp(-np.asarray([1.0, 3.0]))[None, :, None, None])
    a = np.concatenate(
        [
            trace[:, 1:2],
            arrivals,
            trace[:, [2, 3]],
            trace[:, [0], :, :1].repeat(trace.shape[3], axis=3),
        ],
        axis=1,
    )
    return a.transpose(2, 1, 0, 3).astype("f")


def visibility(n, width, temperature=1.0):
    """Smooth probabilities in descending rank order. Independent Bernoulli approximation."""
    if not 0 < width < n or not 0 < temperature < 10:
        raise ValueError("Expected an interior rank threshold")
    return expit((np.log(width) - np.log(np.arange(n) + 0.5)) / temperature)


def gradient(hit, prob):
    """Derivative of expected completion under independent, candidate-only visibility."""
    y = np.asarray(hit)
    p = np.asarray(prob, dtype="d")
    if (
        y.ndim != 2
        or y.dtype != bool
        or p.shape not in ((y.shape[1],), y.shape)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid requirement matrix or display probabilities")
    v = np.where(y, p, 1.0)
    left = np.ones_like(v)
    right = np.ones_like(v)
    left[:, 1:] = np.cumprod(v[:, :-1], axis=1)
    right[:, :-1] = np.cumprod(v[:, :0:-1], axis=1)[:, ::-1]
    return np.where(y, left * right, 0)

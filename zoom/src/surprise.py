"""Learned admission, per-key information loss, normalized query scoring and credit decay."""

from dataclasses import dataclass

import numpy as np

from .landmarks import LIMITS, learned

CAPS = np.array(LIMITS[:-1])


def divergence(positive, alternative):
    """Cost of dropping a term for a product Bernoulli predictive distribution."""
    p = np.asarray(positive, float)
    q = np.asarray(alternative, float)
    if not ((p > 0) & (p < 1) & (q > 0) & (q < 1)).all():
        raise ValueError("Expected finite probabilities strictly between zero and one")
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def bernoulli(pred):
    """Compare the source model with an unrelated chapter. Delete to neutral."""
    p, q = np.clip(np.asarray(pred), 0.001, 0.999).T
    bias = np.log1p(-p) - np.log1p(-q)
    weight = np.log(p / q) - bias
    return weight, bias, divergence(p, q)


@dataclass(frozen=True)
class Recipe:
    admit: str = "positive"
    weight: str = "bm"
    read: str = "binary"
    decay: float = 0.0
    norm: str = "raw"
    exponent: float = 1.0
    center: float = 0.0
    knee: int = 64


def counts(n, mode):
    if mode == "binary":
        return np.ones_like(n, float)
    if mode == "log":
        return np.log(n) + 1
    if mode == "sqrt":
        return np.sqrt(n)
    if mode == "term":
        return np.asarray(n, float)
    raise ValueError(mode)


class Chosen:
    def __init__(self, d, pred):
        self.d = d
        self.n = n = len(d.length)
        self.m = len(d.keys)
        self.background = np.bincount(d.keys, d.count)[d.keys] / d.count.sum()
        self.idf = np.log((n + 1) / (1 + np.bincount(d.keys)[d.keys]))
        self.count = 1 + np.log(d.count)
        gap, logit, plus, own = learned(pred)
        self.ber, self.bias, self.kl = bernoulli(pred)
        self.own = own
        self.q = own - gap
        self.positive = np.maximum(0, gap)
        self.rankings = {}
        self.readings = {}
        self.index = d.index
        self.compact = d.bm * own
        self.diverse = self.positive * (self.idf + 0.5)
        self.scale = d.length / d.length.mean()

    def priority(self, kind):
        d = self.d
        if kind == "positive":
            return self.compact
        if kind == "tfidf":
            return d.tfidf
        if kind == "tfidfp":
            return d.tfidf * self.own
        if kind == "tfidfgap":
            return d.tfidf * self.positive
        if kind == "bm":
            return d.bm
        if kind == "information":
            return self.kl
        if kind == "informative":
            return self.kl * (self.own > self.q)
        if kind == "contrast":
            return self.positive
        if kind == "sqrt":
            return (np.sqrt(self.own) - np.sqrt(np.minimum(self.own, self.q))) ** 2
        if kind == "signal":
            return self.diverse
        if kind == "shared":
            return self.compact + self.diverse
        if kind == "specific":
            return d.bm * self.positive
        if kind == "residual":
            return self.count * (self.own / (self.q + 0.01)) ** 0.5
        raise ValueError(kind)

    def ranks(self, kind):
        if kind not in self.rankings:
            self.rankings[kind] = self.d.ranks(self.priority(kind))
        return self.rankings[kind]

    def weight(self, mode):
        d = self.d
        if mode == "bm":
            return d.bm
        if mode == "tfidf":
            # Cosine query IDF is incorporated here. Query length is constant across chapters.
            return self.count * (1 + self.idf) ** 2
        if mode == "rsj":
            return d.bm * (0.25 + self.idf)
        if mode == "tf":
            return self.count
        if mode == "lift":
            return self.count * (0.25 + self.idf)
        if mode == "square":
            return self.count * (0.25 + self.idf) ** 2
        if mode == "inverse":
            return d.inverse[d.keys]
        if mode == "poisson":
            return np.log1p(d.count / (850 * self.background))
        if mode == "saturate":
            return d.bm * (0.2 + np.sqrt(self.own))
        if mode == "occurrence":
            return np.log1p(self.positive / (self.q + 0.01))
        if mode == "odds":
            return self.ber
        if mode == "specific":
            return np.sqrt(d.bm * self.count * (0.25 + self.idf))
        raise ValueError(mode)

    def projection(self, policy):
        if policy.norm == "bernoulli" and (policy.weight != "odds" or policy.read != "binary"):
            raise ValueError("Bernoulli requires log odds on binary terms")
        if policy.knee <= 0 or policy.decay < 0:
            raise ValueError("Invalid discount")
        r = self.ranks(policy.admit)
        scale = np.maximum(1, r / policy.knee) ** (-policy.decay)
        a = self.weight(policy.weight) * scale
        return r, a

    def calibrate(self, policy, rank, weight, caps):
        """For each resolution return affine maps (scale, offset per key, constant)."""
        d = self.d
        groups = np.searchsorted(caps, rank)
        cell = groups * self.n + d.doc
        length = len(caps) + 1

        def cumulative(values):
            raw = np.bincount(cell, weights=values, minlength=self.n * length)
            return np.cumsum(raw.reshape(length, self.n), axis=0)

        size = (length, self.n)
        rate = np.ones(size)
        intercept = np.zeros(size)
        density = np.zeros(size)
        mode = policy.norm
        if mode == "bernoulli":
            intercept = cumulative(self.bias)
        elif mode == "poisson":
            # Multinomial model for observed tokens, with unobserved terms restored to background.
            density = -np.log1p(cumulative(self.background * np.expm1(weight)))
        elif mode == "length":
            rate[:] = self.scale ** (-policy.exponent)
        elif mode != "raw":
            if mode in ("cosine", "full"):
                magnitude = weight / (1 + self.idf) if policy.weight == "tfidf" else weight
                variance = cumulative(magnitude**2)
                if mode == "full":
                    variance = np.broadcast_to(variance[-1:], size)
            elif mode in ("white", "energy"):
                background = self.background if mode == "white" else self.q
                # Centered score uses the expected mass of unrelated query terms.
                mean = cumulative(background * weight)
                variance = cumulative(background * weight**2)
                if mode == "white":
                    variance = variance - mean**2
                    density = -mean * policy.center
                else:
                    variance -= cumulative((background * weight) ** 2)
                    intercept = -mean * policy.center
            else:
                raise ValueError(mode)
            rate = np.maximum(variance, 1e-16) ** (-0.5 * policy.exponent)
        return rate, density * rate, intercept * rate

    def linear(self, policy, cap):
        """Coefficients of a single immutable level, indexed in source storage order."""
        if cap is not None and cap < 1:
            raise ValueError("Use None for all terms")
        r, a = self.projection(policy)
        x, y, z = self.calibrate(policy, r, a, [] if cap is None else [cap])
        post = a * x[0, self.d.doc]
        keep = np.ones(self.m, bool) if cap is None else r <= cap
        return post * keep, y[0], z[0], keep


class Batch:
    """Sparse product by groups of admissions. Compute all seven levels with one posting pass."""

    def __init__(self, chosen, query):
        self.w = w = chosen
        q = query.tocsc()
        self.n = q.shape[0]
        self.shape = self.n, w.n
        self.size = self.n * w.n
        d = w.d
        if q.shape[1] != len(d.index) or not np.all(q.data > 0):
            raise ValueError("Check vocabulary and term counts")
        start = q.indptr[d.keys]
        times = q.indptr[d.keys + 1] - start
        self.key = key = np.repeat(np.arange(w.m), times)
        where = np.arange(len(key)) + (start - np.cumsum(times) + times)[key]
        self.cell = q.indices[where].astype("int64") * w.n + d.doc[key]
        self.data = q.data[where]
        self.read = {}
        self.count = {}
        self.cells = {}
        for mode in ("binary", "term", "sqrt", "log"):
            self.read[mode] = counts(self.data, mode)
            self.count[mode] = np.bincount(q.indices, counts(q.data, mode), minlength=self.n)

    def solve(self, policy):
        r, a = self.w.projection(policy)
        mode = policy.read
        cells = self.cells
        if policy.admit not in cells:
            cells[policy.admit] = np.searchsorted(CAPS, r)[self.key] * self.size + self.cell
        terms = a[self.key] * self.read[mode]
        z = np.bincount(cells[policy.admit], terms, minlength=self.size * len(LIMITS))
        z = z.reshape(len(LIMITS), *self.shape).cumsum(axis=0)
        x, y, h = self.w.calibrate(policy, r, a, CAPS)
        return z * x[:, None] + y[:, None] * self.count[mode][None, :, None] + h[:, None]

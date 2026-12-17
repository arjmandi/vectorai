"""Design a distribution over nested views using adjacent pair masses.

Every matrix J[i,j] is a joint probability, not a row-normalized transition.
Zero rows or columns are allowed for candidates unreachable at that level.
No complete path array, or square matrix over all levels, is allocated here.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.csgraph import connected_components


def _divide(x, y):
    return np.divide(x, y, out=np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y))), where=y > 0)


def _values(x, n):
    x = np.asarray(x, float)
    if x.shape != n or not np.isfinite(x).all():
        raise ValueError("Check finite scores and dimensions")
    return x


def supports(edges):
    links = tuple(np.asarray(g) for g in edges)
    if not links or any(g.ndim != 2 or g.dtype != bool or min(g.shape) < 1 for g in links):
        raise ValueError("Expected boolean adjacency matrices between successive levels")
    if any(a.shape[1] != b.shape[0] for a, b in zip(links, links[1:], strict=False)):
        raise ValueError("Incompatible levels")
    return links


def count(edges):
    links = supports(edges)
    n = [1] * links[0].shape[0]
    for g in links:
        n = [sum(n[i] for i in np.flatnonzero(column)) for column in g.T]
    return sum(n)


@dataclass(frozen=True)
class Law:
    pair: tuple

    def __post_init__(self):
        seq = tuple(np.array(g, float, copy=True) for g in self.pair)
        if not seq:
            raise ValueError("A path needs at least two levels")
        for i, joint in enumerate(seq):
            if (
                joint.ndim != 2
                or not np.isfinite(joint).all()
                or joint.min(initial=0) < 0
                or abs(joint.sum() - 1) > 2e-10
            ):
                raise ValueError("Invalid pair probabilities")
            if i and (
                seq[i - 1].shape[1] != joint.shape[0]
                or not np.allclose(seq[i - 1].sum(0), joint.sum(1), atol=1e-14, rtol=2e-9)
                or not np.array_equal(seq[i - 1].any(0), joint.any(1))
            ):
                raise ValueError("Inconsistent marginal probabilities")
            joint.flags.writeable = False
        object.__setattr__(self, "pair", seq)

    @cached_property
    def marginal(self):
        return (self.pair[0].sum(1), *(g.sum(0) for g in self.pair))

    @cached_property
    def forward(self):
        return tuple(_divide(g, g.sum(1, keepdims=True)) for g in self.pair)

    @cached_property
    def reverse(self):
        return tuple(_divide(g, g.sum(0, keepdims=True)) for g in self.pair)

    @classmethod
    def create(cls, edges, logits=None):
        """Gibbs law with vertex biases. Rescale at every step to limit dynamic range."""
        links = supports(edges)
        shape = [links[0].shape[0], *(g.shape[1] for g in links)]
        if logits is None:
            logits = [np.zeros(n) for n in shape]
        z = [_values(x, (n,)) for x, n in zip(logits, shape, strict=True)]
        # Work only on vertices reached by a compatible prefix.
        live = [np.ones(shape[0], bool)]
        for g in links:
            live.append(g[live[-1]].any(0))
        if not live[-1].any():
            raise ValueError("No compatible path")
        weights = []
        active = np.ones(shape[-1])
        for k in range(len(shape) - 1, -1, -1):
            if k < len(links):
                active = links[k] @ weights[-1]
            take = live[k] & (active > 0)
            value = np.zeros(shape[k])
            h = z[k][take] + np.log(active[take])
            value[take] = np.exp(h - h.max())
            if not np.all(value[take] > 0):
                raise ArithmeticError("Conditional probabilities underflowed")
            weights.append(value / value.sum())
        p = weights.pop()
        pairs = []
        for g in links:
            raw = g * weights.pop()
            joint = p[:, None] * _divide(raw, raw.sum(1, keepdims=True))
            if ((p[:, None] > 0) & (raw > 0) & (joint == 0)).any():
                raise ArithmeticError("Pair probabilities underflowed")
            p = joint.sum(0)
            pairs.append(joint)
        return cls(tuple(pairs))

    def condition(self, edges):
        """Mean of the sum of edge scores and conditional sums on all active edges."""
        h = [_values(s, g.shape) for s, g in zip(edges, self.pair, strict=True)]
        left = np.zeros(self.pair[0].shape[0])
        out = []
        for step, reverse in zip(h, self.reverse, strict=True):
            a = left[:, None] + step
            out.append(a)
            left = (reverse * a).sum(0)
        mean = float(self.marginal[-1] @ left)
        right = np.zeros_like(left)
        for k in range(len(h) - 1, -1, -1):
            out[k] = np.where(self.pair[k] > 0, out[k] + right, 0.0)
            right = (self.forward[k] * (h[k] + right)).sum(1)
        return mean, tuple(out)

    def gradient(self, scores):
        """Return Cov(z) times a vector of node residuals."""
        h = [_values(x, p.shape) for x, p in zip(scores, self.marginal, strict=True)]
        edge = [
            v[None, :] + (h[0][:, None] if k == 0 else np.zeros((len(h[k]), 1)))
            for k, v in enumerate(h[1:])
        ]
        mean, cond = self.condition(edge)
        joint = [g * (e - mean) for g, e in zip(self.pair, cond, strict=True)]
        return (joint[0].sum(1), *(g.sum(0) for g in joint))

    def peak(self, edges):
        """Maximize additive edge scores over paths of positive probability."""
        v = np.zeros(len(self.marginal[0]))
        for g, step in zip(self.pair, edges, strict=True):
            cost = _values(step, g.shape)
            v = np.where(g > 0, v[:, None] + cost, -np.inf).max(0)
        return float(v.max())


@dataclass(frozen=True)
class Ground:
    """A fixed gauge per connected component, independent of edge weights."""

    present: np.ndarray
    take: np.ndarray

    @classmethod
    def create(cls, g):
        valid = np.asarray(g) > 0
        if valid.ndim != 2 or not valid.any():
            raise ValueError("An active edge is required")
        n, m = valid.shape
        adj = np.zeros((n + m, n + m), bool)
        adj[:n, n:] = valid
        adj[n:, :n] = valid.T
        _, label = connected_components(adj, directed=False)
        _, roots = np.unique(label, return_index=True)
        take = np.ones(n + m, bool)
        take[roots] = False
        return cls(valid, np.flatnonzero(take))

    @property
    def rank(self):
        return len(self.take)

    def resistance(self, w):
        """All adjacent effective resistances and the grounded log determinant."""
        w = _values(w, self.present.shape)
        if (w < 0).any() or not np.array_equal(w > 0, self.present):
            raise ValueError("Changed graph support")
        n, m = w.shape
        a = np.diag(np.r_[w.sum(1), w.sum(0)])
        a[:n, n:] = -w
        a[n:, :n] = -w.T
        k = np.ix_(self.take, self.take)
        mat = a[k]
        factor = np.linalg.cholesky(mat)
        inv = np.linalg.solve(factor, np.eye(self.rank))
        a.fill(0.0)
        a[k] = inv.T @ inv
        d = a.diagonal()
        values = d[:n, None] + d[None, n:] - 2 * a[:n, n:]
        return np.where(self.present, values, 0.0), float(2 * np.log(factor.diagonal()).sum())


@dataclass(frozen=True)
class Result:
    rank: int
    logdet: float
    peak: float
    mean: float
    steps: tuple

    @property
    def relative(self):
        return self.peak / self.rank

    def update(self, law):
        mean, cond = law.condition(self.steps)
        if (
            not np.isfinite(mean)
            or abs(mean / self.rank - 1) > 2e-7
            or any(np.any(v[g > 0] <= 0) for v, g in zip(cond, law.pair, strict=True))
        ):
            raise ArithmeticError("Invalid average or nonpositive leverage")
        # These are the new two-level marginals after the global reweighting.
        # Passing them back to Law keeps their Markov completion only.
        return Law(tuple(g * v / mean for g, v in zip(law.pair, cond, strict=True)))


@dataclass(frozen=True)
class Design:
    links: tuple

    @classmethod
    def on(cls, law):
        return cls(tuple(Ground.create(g) for g in law.pair))

    def measure(self, law):
        rank = 0
        value = mean = 0.0
        steps = []
        for i, (link, g) in enumerate(zip(self.links, law.pair, strict=True)):
            h, ld = link.resistance(g)
            value += ld
            rank += link.rank
            if i:
                p = law.marginal[i]
                rank -= np.count_nonzero(p)
                value -= np.log(p[p > 0]).sum()
                h = np.where(g > 0, h - _divide(1.0, p[:, None]), 0.0)
            steps.append(h)
            mean += np.sum(g * h)
        if rank <= 0 or abs(mean / rank - 1) > 2e-7:
            raise ArithmeticError("Trace and identifiable rank disagree")
        return Result(int(rank), float(value), law.peak(steps), float(mean), tuple(steps))

    def trace(self, law, iterations):
        if type(iterations) is not int or iterations < 0:
            raise ValueError("Expected a nonnegative iteration count")
        last = -np.inf
        for i in range(iterations + 1):
            result = self.measure(law)
            if result.logdet < last - 1e-8 * result.rank:
                raise ArithmeticError("Decreasing path determinant")
            yield i, law, result
            if i < iterations:
                last = result.logdet
                law = result.update(law)

"""An integrated score on horizontal slices of interval containment.

The unconstrained field is fixed by the distribution of literal spans. The two
endpoints are closed by the sentence guard *before* evaluating this objective.
"""

from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, check

OFFSET = 1.0e-3


def support(spans, width, kind):
    """Integer screen origins covering the two endpoints, or just one."""
    a, b = np.asarray(spans, "i8").T
    check((a < b).all() and width >= 1)
    if kind == "left":
        b = a + 1
    elif kind == "right":
        a = b - 1
    else:
        check(kind == "joint")
    lo = b - width
    return lo, np.maximum(a + 1, lo)


def paired_events(sizes, spans, true):
    """Stack separate groups without joining adjacent placement ranges."""
    sizes = np.asarray(sizes)
    check(len(sizes) == len(true) and np.all(sizes > 0) and sum(sizes) == len(spans))
    ix = np.repeat(np.arange(len(sizes)), sizes)
    labels = np.r_[ix, np.arange(len(true))]
    return np.vstack([spans, true]), labels


def prefix(w, n, i, j):
    return np.cumsum(np.bincount(i, w, minlength=n) - np.bincount(j, w, minlength=n))


@dataclass(frozen=True)
class Slice:
    start: np.ndarray
    stop: np.ndarray
    weight: np.ndarray
    truth: np.ndarray
    cover: np.ndarray
    active: int

    @classmethod
    def make(cls, sizes, spans, true, width, kind="joint"):
        both, labels = paired_events(sizes, spans, true)
        a, b = support(both, width, kind)
        # Shift the origin of each domain independently. Sparse coordinates
        # and empty placements cost nothing between adjacent domains.
        lo = min(0, int(a.min()))
        stride = int(b.max()) - lo + 2
        check(max(abs(lo), stride) * (len(sizes) + 1) < 2**62)
        offset = labels * stride - lo
        points, index = np.unique(np.r_[a + offset, b + offset], return_inverse=True)
        i, j = np.split(index, 2)
        n = len(points)
        width_at = np.diff(points, append=points[-1] + 1)
        width_at[points // stride != (points + width_at) // stride] = 0
        count = len(spans)
        p, q = i[:count], j[:count]
        target = prefix(np.ones(len(sizes)), n, i[count:], j[count:])
        check((target >= 0).all() and (target <= 1).all())
        check((target @ width_at) == (b[count:] - a[count:]).sum())
        check(np.array_equal(points[q] - points[p], b[:count] - a[:count]))
        # The offset enters the response and the prediction symmetrically.
        # Subtract the empty-placement constant on the zero-label term.
        weight = width_at.astype("d") / width
        truth = target.astype(bool)
        cover = (points[q] - points[p]) / width
        return cls(p, q, weight, truth, cover, int((width_at * target).sum()))

    def evaluate(self, p, score=False):
        check(p.shape == self.start.shape)
        h = prefix(p, len(self.weight), self.start, self.stop)
        check(np.all(h >= -1.0e-10) and np.all(h <= 1 + 1.0e-10))
        v = self.weight * (self.truth + OFFSET)
        value = None
        if score:
            value = (self.cover * p).sum() - (
                self.weight * (self.truth * np.log(h + OFFSET) + OFFSET * np.log1p(h / OFFSET))
            ).sum()
        adj = np.zeros(len(self.weight) + 1)
        adj[1:] = v / (h + OFFSET)
        np.cumsum(adj, out=adj)
        grad = self.cover - (adj[self.stop] - adj[self.start])
        return value, grad


def explicit(sizes, spans, true, width, p, kind="joint"):
    """Deliberately literal reference. No endpoint events, compressed coordinates or differences."""
    value = 0.0
    grad = np.zeros(len(spans))
    at = 0
    for length, (a, b) in zip(sizes, true, strict=True):
        here = slice(at, at + length)
        s, e = spans[here].T
        x = np.arange(min(a, s.min()) - width, max(b, e.max()) + 1)

        def inside(u, v, x=x):
            first = (x[None, :] <= u[:, None]) & (u[:, None] < x[None, :] + width)
            last = (x[None, :] < v[:, None]) & (v[:, None] <= x[None, :] + width)
            return {"left": first, "right": last, "joint": first & last}[kind]

        yes = inside(np.array([a]), np.array([b]))[0]
        observed = inside(s, e).astype("d")
        mass = p[here] @ observed
        value += (
            mass.sum() - np.log(mass[yes] + OFFSET).sum() - OFFSET * np.log1p(mass / OFFSET).sum()
        ) / width
        grad[here] = observed @ ((mass - yes) / (mass + OFFSET)) / width
        at += length
    return value, grad


class Score:
    """Differentiate the exact objective. Use a positive diagonal surrogate for boosting."""

    def __init__(self, sizes, target, spans, true, weight=1.0, kind="joint"):
        check(kind in ("joint", "marginal") and weight >= 0)
        self.sizes = np.array(sizes, "i8")
        self.starts = np.r_[0, np.cumsum(self.sizes[:-1])]
        self.groups = np.repeat(np.arange(len(sizes)), sizes)
        self.target = np.asarray(target, "d")
        check((self.target >= 0).all() and self.target.shape == (len(spans),))
        check(np.allclose(np.add.reduceat(self.target, self.starts), 1.0, atol=1.0e-10, rtol=0.0))
        versions = ("left", "right") if kind == "marginal" else ("joint",)
        self.fields = (
            tuple(Slice.make(sizes, spans, true, w, k) for k in versions for w in WIDTHS)
            if weight
            else ()
        )
        self.weight = weight

    def segment(self, v):
        return np.add.reduceat(v, self.starts)[self.groups]

    def logp(self, z):
        x = z - np.maximum.reduceat(z, self.starts)[self.groups]
        return x - np.log(self.segment(np.exp(x)))

    def evaluate(self, z, loss=True):
        lp = self.logp(z)
        p = np.exp(lp)
        raw = -np.sum(self.target * lp) if loss else 0.0
        grad = p - self.target
        extra = 0.0
        if self.fields:
            change = np.zeros(len(z))
            for f in self.fields:
                value, d = f.evaluate(p, loss)
                if loss:
                    extra += value
                change += d
            extra /= len(self.fields)
            grad += self.weight / len(self.fields) * p * (change - self.segment(change * p))
        return raw, extra, grad, p

    def __call__(self, z, _):
        _, _, grad, p = self.evaluate(z, False)
        return grad, np.maximum((1 + 0.5 * self.weight) * p * (1 - p), 1.0e-7)

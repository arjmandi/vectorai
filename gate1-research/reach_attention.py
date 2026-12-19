"""Bound the support of an attention head with paid-position-specific score intervals."""

import numpy as np
from reach_box import retain, transform
from relation_attention import HEADS, SIZE


def ratio(v, low, high):
    """Maximum weighted mean with independent nonnegative weight intervals."""
    if v.shape != low.shape or low.shape != high.shape or v.ndim != 2:
        raise ValueError("Incompatible score arrays")
    if np.any((low < 0) | (low > high)) or np.any(high.sum(1) <= 0):
        raise ValueError("Invalid weight intervals")
    order = np.argsort(-v, axis=1)
    delta = high - low
    d0 = low.sum(1)[:, None]
    n0 = (v * low).sum(1)[:, None]
    ds = np.cumsum(np.take_along_axis(delta, order, axis=1), axis=1) + d0
    ns = np.cumsum(np.take_along_axis(delta * v, order, axis=1), axis=1) + n0
    values = np.divide(ns, ds, where=ds > 0, out=np.full_like(ns, -np.inf))
    initial = np.divide(n0, d0, where=d0 > 0, out=np.full_like(n0, -np.inf))
    return np.maximum(initial[:, 0], np.max(values, axis=1))


def grouped_dot(query, key, starts, tile=128):
    n = len(starts)
    low = np.empty((n, n))
    high = np.empty_like(low)
    for i in range(0, n, tile):
        stop = min(n, i + tile)
        start = starts[i]
        end = starts[stop] if stop < n else len(query)
        idx = starts[i:stop] - start
        scores = query[start:end] @ key.T
        low[i:stop] = np.minimum.reduceat(np.minimum.reduceat(scores, idx, axis=0), starts, axis=1)
        high[i:stop] = np.maximum.reduceat(np.maximum.reduceat(scores, idx, axis=0), starts, axis=1)
    return low, high


class AtPosition:
    def __init__(self, box, eps=0.005):
        self.box = box
        self.keep, tail = retain(box.high, box.winner, eps)
        self.n = len(box.winner)
        self.start = np.r_[0, np.cumsum(self.keep.sum(1))[:-1]]
        self.active = np.where(self.keep)[0]
        self.anchor = box.low.sum(1)
        self.tail = np.minimum(tail, 1.0 - self.anchor)
        self.query, self.key = transform(box.flow)
        bucket, steps, diag = box.flow.graph
        net = box.flow.net
        bias = net.bias.detach().numpy()[:, bucket.numpy()]
        self.pos = bias - net.distance.detach().numpy()[:, None, None] * steps.numpy()
        self.pos[:, diag.numpy()] = -np.inf
        self.weights = [self.bracket(h) for h in range(HEADS)]

    def anchors(self, x):
        return x[self.box.ii, self.box.winner]

    def feasible(self, x):
        floor = self.anchor[self.active, None]
        return self.anchors(x)[self.active] * floor + (1.0 - floor) * x[self.keep]

    def radius(self, x):
        dist = x - self.anchors(x)[:, None, :]

        def norm(a):
            return np.sqrt(np.einsum("ijk,ijk->ij", a, a))

        amount = np.max(norm(dist), axis=1) * self.tail
        return amount, np.max(norm(x), axis=1)

    def bracket(self, h):
        k = slice(h * SIZE, (h + 1) * SIZE)
        query, key = self.query[:, :, k], self.key[:, :, k]
        q = self.feasible(query)
        x = self.feasible(key)
        lo, hi = grouped_dot(q, x, self.start, 16)
        dq, nq = self.radius(query)
        dx, nx = self.radius(key)
        slack = dq[:, None] * nx[None, :] + nq[:, None] * dx[None, :] + 1.0e-10
        ell = lo - slack + self.pos[h]
        cap = hi + slack + self.pos[h]
        shift = cap.max(1, keepdims=True)
        return np.exp(ell - shift), np.exp(cap - shift)

    def directional(self, lines, h):
        """One projected upper endpoint per possible sending position."""
        k = slice(h * SIZE, (h + 1) * SIZE)
        pts = self.box.values[:, :, k]
        mat = lines[:, k] @ self.feasible(pts).T
        reach = np.maximum.reduceat(mat, self.start, axis=1)
        env = self.box.env
        high = (
            lines[:, k] @ (env.low[k] + env.high[k])
            + np.abs(lines[:, k]) @ (env.high[k] - env.low[k])
        ) * 0.5
        base = lines[:, k] @ self.anchors(pts).T
        return reach + (high[:, None] - base) * self.tail[None, :]

    def support(self, lines, recipient, batch=128):
        bound = np.zeros(len(lines))
        for h, (lower, upper) in enumerate(self.weights):
            for i in range(0, len(lines), batch):
                part = slice(i, i + batch)
                idx = recipient[part]
                vertex = self.directional(lines[part], h)
                bound[part] += ratio(vertex, lower[idx], upper[idx])
        return bound

    def refine(self, limit=1.0):
        box = self.box
        prior = box.prior()
        active = np.flatnonzero(box.gap < limit)
        gap = box.gap[active]
        for m, b in box.forms:
            value = self.support(m[active], box.rows[active])
            ceiling = box.env.scale * (b[active] + value)
            gap = np.maximum(gap, prior[active] - ceiling)
        box.gap[active] = gap
        box.refresh()
        return dict(active=len(self.active), contrasts=len(active), tail=float(self.tail.max()))

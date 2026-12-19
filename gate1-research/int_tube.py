"""An invariant certainty region for the all-depth hard winner, verified with integer bounds."""

import numpy as np
from int_interval import (
    Box,
    E,
    S,
    attend,
    ceil,
    expneg,
    fraction,
    guard,
    mul,
    plus,
    point,
    scale,
    softmax,
    total,
)
from relation_attention import HEADS, SIZE


def residual(logits, valid, winner, prior=None, components=False):
    """Bound 1-p_w by a one-sided ratio of weights. The outer sums use Python integers."""
    index = np.arange(len(winner))
    best = logits.l[index, winner]
    peaks = np.where(valid, logits.h, -(1 << 60)).max(1)
    if np.any(best > peaks):
        raise ValueError("Invalid winning index")
    arg = np.where(valid, plus(peaks[:, None], -logits.h), 0)
    # Evaluate exp(-z/2) twice for higher resolution near the rate floor.
    hi = expneg(arg // 2)[1]
    lo = expneg(ceil(plus(peaks, -best), 2))[0]
    b = lo.astype(object) ** 2
    t = np.where(valid, hi, 0).astype(object) ** 2
    t[index, winner] = 0
    if prior is not None:
        b *= prior.l[index, winner].astype(object)
        t *= prior.h.astype(object)
    if components:
        return ceil(t * S, np.maximum(b[:, None] + t, 1)).astype("i8")
    sums = t.sum(1)
    if np.any(b + sums <= 0):
        raise ValueError("No mass")
    return ceil(sums * S, b + sums).astype("i8")


def stack(parts):
    return Box(np.hstack([a.l for a in parts]), np.hstack([a.h for a in parts]))


def occupancy(y, winner, eps):
    """Any point with residual mass at most eps, in 1/S units."""
    i = np.arange(len(eps))
    a = y[i, winner]
    if eps.ndim == 2:
        delta = y - a[:, None, :]
        low = total(mul(eps[:, :, None], np.minimum(0, delta.l)), 1) // S
        high = ceil(total(mul(eps[:, :, None], np.maximum(0, delta.h)), 1), S)
        return a + Box(low, high)
    lo = np.minimum(y.l.min(1), a.l)
    h = np.maximum(y.h.max(1), a.h)
    widen = Box(eps[:, None], eps[:, None])
    return a + widen * Box(plus(lo, -a.l), plus(h, -a.h))


def distance(n):
    """Enclose natural log(1+offset) and its frozen single precision input separately."""
    from relation_attention import geometry

    index, steps, diag = geometry(n)
    fixed = point(steps.numpy()[0])
    lo, hi = fixed.l.copy(), fixed.h.copy()
    # exp(-x) >= 1/d proves x <= log(d), and conversely.
    for j in range(1, n):
        pad = 1
        while int(expneg(lo[j])[0]) * (j + 1) < E:
            lo[j] -= pad
            pad *= 2
        pad = 1
        while int(expneg(hi[j])[1]) * (j + 1) > E:
            hi[j] += pad
            pad *= 2
    k = np.abs(np.arange(n)[:, None] - np.arange(n))
    if not np.array_equal(steps.numpy(), steps.numpy()[0][k]):
        raise ValueError("Inconsistent frozen geometry")
    return index.numpy(), Box(lo[k], hi[k]), ~diag.numpy()


def counts(g, valid, winner, eps, base):
    n = len(g)
    i = np.arange(n)
    lo = np.zeros_like(valid, dtype="i8")
    h = np.broadcast_to(eps[:, None], valid.shape).copy() if eps.ndim == 1 else eps.copy()
    lo[i, winner] = S - row_total(eps)
    h[i, winner] = S

    def incoming(x):
        guard(n * S)
        a = np.zeros((int(g.max()) + 1, x.shape[1]), dtype="i8")
        np.add.at(a, g, x)
        return a[g] - x

    if np.min(base.l[valid]) < 1:
        raise ValueError("The count floor might bind")
    return base + Box(incoming(lo), incoming(h))


def row_total(eps):
    return eps if eps.ndim == 1 else total(eps, 1)


class Tube:
    def __init__(self, f, news, components=False):
        self.components = components
        self.f = f
        self.valid = f.valid.numpy()
        self.g = f.g.numpy()
        self.n = len(self.g)
        self.winner = f.local.numpy().argmax(1)
        self.ii = np.arange(self.n)
        self.ll = point(f.like.numpy())
        logits = point(news[self.g].numpy()) * fraction(3, 4)
        self.initial = residual(self.ll + logits, self.valid, self.winner, components=components)
        self.base = softmax(logits, self.valid) * point(f.rate)
        self.v = point(f.directions.numpy())
        self.center = self.v.reduce(1).div(self.valid.sum(1)[:, None])
        self.net = {k: point(x.detach().numpy()) for k, x in f.net.state_dict().items()}
        self.index, self.steps, self.allowed = distance(self.n)
        self.affine()

    def affine(self):
        # Project each distinct alternative before applying occupancy bounds.
        _, ix, back = np.unique(
            self.f.rows.numpy().reshape(-1), return_index=True, return_inverse=True
        )
        a, b = np.unravel_index(ix, self.valid.shape)
        v = self.v[a, b]
        w = self.net
        q = w["query.weight"].T
        lo = v.l.shape[1]
        base = v @ q[:lo]
        self.shift = self.center @ q[lo:] + w["query.bias"]
        ids = back.reshape(self.valid.shape)
        if not (np.array_equal(v.l[ids], self.v.l) and np.array_equal(v.h[ids], self.v.h)):
            raise ValueError("Repeated directions changed")
        self.query = base[ids]
        self.key = (v @ w["key.weight"].T)[ids]
        self.value = (v @ w["value.weight"].T)[ids]
        self.offset = []
        for h in range(HEADS):
            self.offset.append(w["bias"][h, self.index] - w["distance"][h] * self.steps)

    def raw(self, eps):
        q = occupancy(self.query, self.winner, eps) + self.shift
        k = occupancy(self.key, self.winner, eps)
        v = occupancy(self.value, self.winner, eps)
        heads = []
        for h in range(HEADS):
            j = slice(h * SIZE, (h + 1) * SIZE)
            raw = (q[:, j] @ k[:, j].T).div(4) + self.offset[h]
            heads.append(attend(raw, self.allowed, v[:, j]))
        return stack(heads)

    def target(self, eps):
        expected = self.valid.shape if self.components else (self.n,)
        if (
            eps.shape != expected
            or eps.dtype != np.int64
            or np.any(eps < 0)
            or np.any(row_total(eps) >= S // 2)
        ):
            raise ValueError("Expected a strict majority region")
        if self.components and (np.any(eps[~self.valid]) or np.any(eps[self.ii, self.winner])):
            raise ValueError("Unexpected competitor cap")
        w = self.net
        x = self.raw(eps)
        hidden = (x @ w["up.weight"].T + w["up.bias"]).tanh()
        # Combine the contrast with output weights before uncertain states.
        base = self.v[self.ii, self.winner][:, None, :]
        delta = self.v - base
        i, j = np.where(self.valid)
        d = delta[i, j]
        lin = d @ w["emit.weight"]
        curved = d @ w["down.weight"]
        score = ((lin * x[i]).reduce(1) + (curved * hidden[i]).reduce(1)) * scale()
        lo = np.zeros_like(self.ll.l)
        hi = np.zeros_like(self.ll.h)
        lo[i, j], hi[i, j] = score.l, score.h
        lo[self.ii, self.winner] = hi[self.ii, self.winner] = 0
        prior = counts(self.g, self.valid, self.winner, eps, self.base)
        return residual(
            self.ll + Box(lo, hi), self.valid, self.winner, prior, components=self.components
        )

    def run(self, limit=8):
        def pad(x):
            if not self.components:
                return np.maximum(64, x + 8)
            return np.where(x > 1, x + np.maximum(2, x // 16), x)

        eps = pad(self.initial)
        out = []
        for _ in range(limit):
            if np.any(row_total(eps) >= S // 2):
                break
            bound = self.target(eps)
            margin = eps - np.maximum(bound, self.initial)
            if self.components:
                margin = np.where((eps == 0) & (margin == 0), S, margin).min(1)
            j = int(margin.argmin())
            out.append(
                dict(
                    max_eps=int(row_total(eps).max()),
                    max_initial=int(row_total(self.initial).max()),
                    max_target=int(row_total(bound).max()),
                    failed=int((margin < 0).sum()),
                    least_slack=int(margin[j]),
                    worst_position=j,
                )
            )
            if np.all(margin >= 0):
                return True, out, eps
            eps = np.maximum(eps, pad(bound))
        return False, out, eps

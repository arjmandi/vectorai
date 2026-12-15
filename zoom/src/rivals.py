"""An information boundary at the last purchase. No complete score table is retained."""

from dataclasses import dataclass

import numpy as np

from .radius import Offer, overlap
from .recovery import Context, begin, norm, stack

DELTA = np.array([-10, -6, -4, -2.5, -1.5, -0.75, -0.3, 0, 0.3, 0.75, 1.5, 2.5, 4, 6, 10])
RAW = np.linspace(-18, 18, 17)[1:-1]
BINS = (1, 2, 4, 8, 16)


def local(c, i, j, u, w, before, after):
    """Own observations, retrieval priority and the unreviewed features."""
    a = c.a
    x, y = a["starts"][i, j], a["ends"][i, j]
    f, g = before[:, :2].T
    lft, stop = after[:, :2].T
    prior = c.a["prior"][i, j]
    price = c.costs[i, j, 3]
    change = norm(after) - norm(before)
    return stack(
        [
            c.features[i, j],
            prior,
            c.rank[i, j],
            j,
            price,
            c.a["lengths"][i, j],
            c.a["question"][i],
            u,
            w,
            w > 0,
            w == 4,
            np.where(w > 0, c.costs[i, j, w - 1], 0),
            np.where(u > 0, c.costs[i, j, u - 1], 0),
            before,
            after,
            norm(before),
            norm(after),
            change,
            abs(change),
            lft == x,
            stop == y,
            overlap(lft, stop, x, y),
            overlap(lft, stop, f, g),
            lft == f,
            stop == g,
            stop - lft,
            g - f,
            (f == x) & (g == y),
            prior + 1.5 * norm(after),
        ]
    )


def cheap(c, i, j):
    return stack([c.a["starts"][i, j], c.a["ends"][i, j], np.zeros((len(i), 3))])


@dataclass
class Last:
    start: Offer
    follow: np.ndarray
    fresh: np.ndarray

    @classmethod
    def acquire(cls, a, opening, follow, invoke):
        c = Context(a)
        if (
            follow.shape != c.full.shape
            or follow.dtype.kind not in "iu"
            or follow.min() < 0
            or follow.max() > 4
            or not np.array_equal(c.literal(opening), opening)
        ):
            raise ValueError("Invalid paid schedule")
        first = begin(c, opening, invoke)
        start = Offer(c, opening, first)
        i, j = np.nonzero(follow)
        if not start.valid[i, j, follow[i, j] - 1].all():
            raise ValueError("Uncharged or repeated purchase")
        item = np.full((*follow.shape, 5), np.nan, "f")
        if len(i):
            y = invoke(i, j, follow[i, j])
            if y.shape != (len(i), 5) or not np.isfinite(y).all() or (y[:, 0] >= y[:, 1]).any():
                raise ValueError("Missing or empty purchased answer")
            item[i, j] = y
        return cls(start, follow, item)

    def history(self):
        c = self.start.c
        i, j = np.indices(self.follow.shape)
        q, r = i.ravel(), j.ravel()
        old = cheap(c, q, r).reshape(*i.shape, 5)
        old[c.r, c.first] = self.start.first
        u = np.zeros_like(self.follow)
        u[c.r, c.first] = self.start.w
        new = np.where((self.follow > 0)[:, :, None], self.fresh, old)
        w = np.maximum(self.follow, u)
        previous = np.where(self.follow == 0, 0, u)
        earlier = np.where((previous == 0)[:, :, None], cheap(c, q, r).reshape(*i.shape, 5), old)
        return previous, w, earlier, new

    def choices(self):
        """Column zero is the first reply. Next columns are second-wave replies by rank."""
        c = self.start.c
        width = np.column_stack([self.start.w, self.follow])
        rank = np.column_stack([c.first, np.broadcast_to(np.arange(c.m), self.follow.shape)])
        valid = np.column_stack([np.ones(c.n, bool), self.follow > 0])
        observed = np.concatenate([self.start.first[:, None, :], self.fresh], axis=1)
        return valid, rank, width, observed


def possible(choices):
    """Eliminate only impossible teacher winners. Original and subsequent answers can coincide."""
    valid, rank, width, y = choices
    full = (width == 4) & valid
    score = np.where(full, y, -np.inf)
    # Here y is the complete comparison score already including the prior.
    # Place known scores in original retrieval order before tie-breaking.
    if y.shape != valid.shape or not np.isfinite(y[full]).all():
        raise ValueError("Nonfinite known scores")
    n, m = valid.shape
    table = np.full((n, m - 1), -np.inf)
    row, col = np.nonzero(full)
    table[row, rank[row, col]] = score[row, col]
    best = table.argmax(1)
    has = np.isfinite(table[np.arange(n), best])
    paid = np.take_along_axis(np.isfinite(table), rank, axis=1)
    # Keep one representative for exact duplicates at a completely read address.
    answer = valid & (~paid | (full & (rank == best[:, None])))
    if not answer.any(1).all() or not (answer & full).sum() == has.sum():
        raise ValueError("Dominance erased all possible replies")
    return answer


def slate(last):
    c = last.start.c
    ok, rank, width, y = last.choices()
    q = c.a["prior"][c.r[:, None], rank]
    s = q + 1.5 * norm(y)
    return ok, rank, width, y, s, possible((ok, rank, width, s))


def direct_features(last, rivals):
    """One feature row per buy plus one for the answer already in hand."""
    c = last.start.c
    ok, rank, w, y, fullscore, _ = slate(last)
    i, t = np.nonzero(ok)
    j = rank[i, t]
    other = np.where((t == 0) & (last.follow[i, j] > 0), j + 1, 0)
    other = np.where((t != 0) & (j != c.first[i]), t, other)
    # Local signals include both observations when a source is revisited.
    a, b = w[i, other], w[i, t]
    lo = np.minimum(a, b)
    high = np.maximum(a, b)
    earlier = np.where((a < b)[:, None], y[i, other], y[i, t])
    latest = np.where((a < b)[:, None], y[i, t], y[i, other])
    same = t == other
    lo = np.where(same, 0, lo)
    earlier[same] = cheap(c, i[same], j[same])
    features = local(c, i, j, lo, high, earlier, latest)
    own = y[i, t]
    est = np.where(w > 0, fullscore, c.raw_priority[c.r[:, None], rank] + 15)
    x = [features, t == 0, w[i, t], own, norm(own), est[i, t], a, b, b == 4]
    if rivals:
        shadow = rank[i] != j[:, None]
        visible = ok[i] & shadow
        known = (w[i] == 4) & visible

        def top(valid):
            val = np.where(valid, est[i], -1000.0)
            which = val.argmax(1)
            s = val[np.arange(len(i)), which]
            any_ = valid.any(1)
            return [
                any_,
                s,
                est[i, t] - s,
                np.where(any_, rank[i, which], -1),
                np.where(any_, w[i, which], -1),
                valid.sum(1),
            ]

        x.extend(top(visible))
        x.extend(top(known))
        x.extend(
            [
                np.sum((est[i] > est[i, t, None]) & visible, 1),
                np.sum(((est[i] + 1) > est[i, t, None]) & visible, 1),
                np.sum(visible & (w[i] == 0), 1),
            ]
        )
    return stack(x), i, t


def sample(c, g, count):
    """Observed ranks and known lengths only. The first call cannot depend on a hidden result."""
    for _ in range(count):
        w = c.literal(g.integers(0, 5, size=c.n))
        total = g.choice([0, 1, 2, 3, 4, 7], c.n)
        order = g.integers(0, 3, size=c.n)
        random = np.argsort(g.random(c.full.shape), 1)
        rank = np.where(
            order[:, None] == 0, np.arange(c.m), np.where(order[:, None] == 1, c.rank, random)
        )
        turn = (g.random(c.n) < 0.5) & (w < 4)
        rank[c.r[turn], c.first[turn]] = -1
        rank[c.r[w == 4], c.first[w == 4]] = c.m
        chosen = np.argsort(np.argsort(rank, axis=1), axis=1) < total[:, None]
        valid = (c.a["lengths"][:, :, None] > np.array([64, 96, 128, 384])) | (np.arange(4) == 3)
        valid[c.r, c.first] &= np.arange(1, 5) > w[:, None]
        scores = np.where(valid, g.random(valid.shape), -1)
        second = np.where(chosen & valid.any(2), np.argmax(scores, axis=2) + 1, 0)
        yield w, second

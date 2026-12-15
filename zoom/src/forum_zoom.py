"""Reading decisions that predict rank crossings in the recipient's title coordinates."""

from dataclasses import dataclass

import numpy as np

from .discount_curve import discounts
from .review_spend import SCALE, allocate

WIDTHS = (4, 8, 16, 32)
SIZES = (0, 1, 2, 4, 8, 12, 16, 24, 32)
TIMES = (0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Action:
    count: int
    scale: float = 0.0
    mix: bool = False

    @property
    def name(self):
        if not self.count:
            return "none"
        return f"{self.count}_{int(100 * self.scale)}_" + ("mix" if self.mix else "front")


def menu(d):
    if d not in WIDTHS:
        raise ValueError("Check opening depth")
    return [Action(0)] + [
        Action(k, a, m)
        for k in SIZES
        if 0 < k <= d
        for a in TIMES
        for m in ((False, True) if k < d else (False,))
        if k > 1 or m
    ]


def path(t, change, act, ids):
    """IDs in title order. Sorting on the prefix costs only its observed replies."""
    a = np.asarray(t, "d")
    delta = np.asarray(change, "d")
    d = a.shape[-1]
    k = act.count
    if (
        k < 0
        or k > d
        or not 0 <= act.scale <= 1
        or delta.shape[:-1] != a.shape[:-1]
        or delta.shape[-1] < k
        or ids.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(delta[..., :k]).all()
    ):
        raise ValueError("Check reading action")
    if k == 0:
        return np.broadcast_to(np.arange(d), a.shape)
    m = d if act.mix else k
    v = a[..., :m].copy()
    v[..., :k] += act.scale * delta[..., :k]
    order = np.lexsort((ids[..., :m], -v), axis=-1)
    if m == d:
        return order
    all_idx = np.broadcast_to(np.arange(d), a.shape).copy()
    all_idx[..., :m] = order
    return all_idx


def utility(order, marked):
    c = min(order.shape[-1], 10)
    return np.take_along_axis(marked, order[..., :c], -1) @ discounts(c)


def improvements(t, delta, ids, marked):
    d = t.shape[-1]
    base = marked[..., :10] @ discounts(min(d, 10))
    return np.stack([utility(path(t, delta, ac, ids), marked) - base for ac in menu(d)], axis=-1)


def cheapest(values, fee, cap):
    """At most 64 questions and 16 distinct prices per row. Keep the whole arriving queue."""
    x, y = np.asarray(values, "d"), np.asarray(fee)
    n = len(x)
    if (
        x.ndim != 2
        or x.shape != y.shape
        or n < 1
        or n > 64
        or x.shape[1] > 16
        or not np.isfinite(x).all()
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or not isinstance(cap, (int, np.integer))
        or not 0 <= cap <= 2_000_000
        or y.min(1).sum() > cap
    ):
        raise ValueError("Check quote")
    if n <= 32:
        return allocate(x, y, int(cap)).choice
    pivot = n // 2
    segs = (slice(0, pivot), slice(pivot, n))
    left, right = [allocate(x[s], y[s], int(cap)) for s in segs]
    j = np.searchsorted(right.cost, cap - left.cost, side="right") - 1
    i = np.flatnonzero(j >= 0)
    score = left.gain[i] + right.gain[j[i]]
    price = left.cost[i] + right.cost[j[i]]
    ix = np.lexsort((i, price, -score))[0]
    limits = (left.cost[i[ix]], right.cost[j[i[ix]]])
    ans = np.concatenate(
        [allocate(x[s], y[s], int(u)).choice for s, u in zip(segs, limits, strict=True)]
    )
    at = np.arange(n)
    assert y[at, ans].sum() == price[ix]
    assert np.rint(SCALE * x[at, ans]).astype("i8").sum() == score[ix]
    return ans


def deals(gains, fees, cap, k):
    """Deduplicate same-depth score formulas before allocating, preserving the winning ID."""
    x = np.asarray(gains, "d")
    cost = np.asarray(fees)
    if (
        x.ndim != 2
        or k.ndim != 1
        or x.shape[1] != len(k)
        or cost.shape != (len(x), len(np.unique(k)))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Check menu size")
    best = []
    for depth in np.unique(k):
        ids = np.flatnonzero(k == depth)
        best.append(ids[np.argmax(x[:, ids], axis=1)])
    which = np.stack(best, axis=1)
    slim = np.take_along_axis(x, which, axis=1)
    choice = cheapest(slim, cost, cap)
    return which[np.arange(len(x)), choice]


def feasible(lengths, cap, wanted):
    a = np.asarray(lengths)
    if (
        a.ndim != 2
        or not a.size
        or a.shape[1] != 32
        or a.min() < 1
        or a.dtype.kind not in "iu"
        or cap < 0
        or wanted not in WIDTHS
    ):
        raise ValueError("Check feasible opening")
    return max([0] + [k for k in WIDTHS if k <= wanted and a[:, :k].sum() <= cap])


@dataclass
class Seen:
    order: np.ndarray
    ids: np.ndarray
    title: np.ndarray
    tcost: np.ndarray
    bcost: np.ndarray
    rank: np.ndarray

    @classmethod
    def first(cls, ids, title, tcost, bcost, rank):
        n, d = title.shape
        if (
            d not in WIDTHS
            or not np.isfinite(title).all()
            or ids.shape != (n, 32)
            or tcost.shape != ids.shape
            or bcost.shape != ids.shape
            or rank.shape != (n, 32, 4)
        ):
            raise ValueError("Check observed prefix")
        order = np.lexsort((ids[:, :d], -title), axis=1)

        def take(a):
            return np.take_along_axis(a, order, axis=1)

        return cls(
            order,
            take(ids),
            take(title),
            take(tcost),
            take(bcost),
            np.take_along_axis(rank, order[:, :, None], axis=1),
        )

    def price(self):
        d = self.title.shape[1]
        k = [x for x in SIZES if x <= d]
        return (
            self.tcost.sum(1, keepdims=True)
            + np.column_stack([np.zeros(len(self.title), "i"), self.bcost.cumsum(1)])[:, k]
        )


def observations(s, visible=True):
    """Features of the paid opening. The blind control restores original rank order."""
    # Sorted positions, rank-1 margin, spread, prices and original channel strengths.
    d = s.title.shape[1]
    j = np.unique(np.minimum([0, 1, 2, 3, 7, 15, 31], d - 1))
    v = s.order if visible else np.broadcast_to(np.arange(d), s.title.shape)
    perm = np.broadcast_to(np.arange(d), v.shape) if visible else np.argsort(s.order, axis=1)
    a = np.take_along_axis(s.rank, perm[:, :, None], axis=1)[:, j]
    f = [
        np.log1p(v[:, j]),
        np.log1p(a).mean(-1),
        np.log1p(a.min(-1)),
        (a <= 3).mean(-1),
        np.log1p(np.take_along_axis(s.tcost, perm, axis=1)[:, j]),
        np.log1p(np.take_along_axis(s.bcost, perm, axis=1)[:, j]),
    ]
    if visible:
        t = s.title
        f.extend([t[:, j], t[:, :1] - t[:, j], (t[:, 0] - t[:, 1])[:, None], t.std(1)[:, None]])
    return np.concatenate(f, axis=1)

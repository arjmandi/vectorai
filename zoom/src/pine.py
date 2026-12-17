"""Allocate six-layer blocks to wordpieces before jointly encoding a passage."""

from dataclasses import dataclass

import numpy as np

from .oak import allocations, quantize
from .rowan import check

MAIN = "heat"
SELECTORS = (MAIN, "raw", "nested", "attention", "uniform", "endpoint", "window", "matched")
FRACTIONS = (0.125, 0.25, 0.5)


def diffuse(v, valid, steps=4):
    """Euler updates with zero flux across each end. The padded tail is impermeable."""
    a = np.asarray(v, dtype=float)
    check(
        a.ndim == 2
        and a.shape == valid.shape
        and valid.dtype == bool
        and isinstance(steps, int)
        and steps >= 0
    )
    y = np.where(valid, a, 0.0)
    links = valid[:, :-1] & valid[:, 1:]
    for _ in range(steps):
        flow = 0.25 * np.diff(y, axis=1) * links
        y[:, :-1] += flow
        y[:, 1:] -= flow
    return y


def visible(n):
    check(n.ndim == 1 and len(n) > 0 and n.dtype.kind in "iu" and n.min() > 0 and n.max() <= 381)
    return np.arange(n.max()) < n[:, None]


def demand(n, rate):
    check(rate in FRACTIONS or rate == 1)
    return np.ceil(n * rate).astype(int)


def sequence(score, mask, high, low):
    """Use exactly high early positions and low late positions in stable score order."""
    order = np.argsort(np.where(mask, -score, np.inf), axis=1, kind="stable")
    tier = np.zeros_like(score, dtype=np.int8)
    rank = np.arange(tier.shape[1])
    np.put_along_axis(
        tier, order, (rank < high[:, None]).astype("i1") + (rank < low[:, None]), axis=1
    )
    return tier


def window(p, n, count):
    total = np.column_stack((np.zeros(len(p)), np.cumsum(p, axis=1)))
    start = np.arange(p.shape[1])
    end = start + count[:, None]
    sums = np.take_along_axis(total, np.minimum(end, p.shape[1]), axis=1) - total[:, :-1]
    left = np.where(end <= n[:, None], sums, -np.inf).argmax(1)[:, None]
    return (2 * ((start >= left) & (start < left + count[:, None]))).astype("i1")


def gains(p, g, late):
    early = 0.45 * (g - 0.25 * late)
    final = 0.55 * p + 0.45 * g
    return np.stack((early, final - early), axis=-1)


def allocate(p, g, late, mask, count, nested):
    value = gains(p, g, late)
    anchor = np.arange(p.shape[1]) == np.where(mask, p, -np.inf).argmax(1)[:, None]
    rest = mask & ~anchor
    paid = (2 * anchor).astype("i1")
    if rest.any():
        ptr = np.r_[0, np.cumsum(rest.sum(1))]
        paid[rest] = allocations(quantize(value[rest]), ptr, 2 * (count - 1), nested)
    return paid


def predict(forecast, n, method, rate):
    mask = visible(n)
    v = np.asarray(forecast, dtype=float)
    check(
        method in SELECTORS
        and v.shape == (*mask.shape, 5)
        and np.isfinite(v).all()
        and (v >= 0).all()
        and np.abs(v.sum(1) - 1.0).max() < 0.002
        and not v[~mask].any()
    )
    p = v[:, :, :2].mean(2)
    g, later, a = v[:, :, 2], v[:, :, 3], v[:, :, 4]
    width = demand(n, rate)
    if method == "window":
        cost = window(p, n, width)
    elif method in ("uniform", "endpoint"):
        cost = sequence(p if method == "endpoint" else 0.55 * p + 0.45 * g, mask, width, width)
    else:
        if method == "attention":
            g = later = a
        if method != "raw":
            g = 0.5 * (g + diffuse(g, mask))
            later = 0.5 * (later + diffuse(later, mask))
        cost = allocate(p, g, later, mask, width, method == "nested")
        if method == "matched":
            cost = sequence(0.55 * p + 0.45 * a, mask, (cost >= 1).sum(1), (cost == 2).sum(1))
    check(
        not cost[~mask].any()
        and np.array_equal(cost.sum(1), 2 * width)
        and np.all((cost == 2).any(1))
    )
    return cost


def locations(pack, cost):
    valid = visible(pack.length)
    check(
        cost.shape == valid.shape
        and cost.dtype.kind in "iu"
        and not cost[~valid].any()
        and np.isin(cost, (0, 1, 2)).all()
        and np.all((cost == 2).any(1))
    )
    stage = np.zeros_like(pack.ids, dtype=np.int8)
    stage[pack.doc] = cost[valid]
    return stage


@dataclass(frozen=True)
class Layout:
    ids: np.ndarray
    types: np.ndarray
    early: np.ndarray
    first: np.ndarray
    gather: np.ndarray
    final: np.ndarray
    late: np.ndarray
    offer: np.ndarray
    keep: np.ndarray

    @classmethod
    def make(cls, pack, cost):
        stage = locations(pack, cost)
        keep = stage == 2
        early, first = pack.rows(stage > 0)
        late, final = pack.rows(keep)
        lookup = np.cumsum(first, axis=1) - 1
        reverse = np.zeros_like(pack.ids, dtype="i")
        i, j = np.nonzero(first)
        reverse[i, early[i, j]] = lookup[i, j]
        src = np.take_along_axis(reverse, late, axis=1)
        check(np.array_equal(np.take_along_axis(early, src, axis=1), late))
        ids = np.take_along_axis(pack.ids, early, axis=1)
        types = np.take_along_axis(pack.types, early, axis=1)
        offer = ((late == 0) | np.take_along_axis(keep, late, axis=1)) & final
        check(
            (offer.sum(1) == keep.sum(1) + 1).all()
            and (late[:, 0] == 0).all()
            and np.array_equal(first.sum(1) + final.sum(1), cost.sum(1) + 2 * (pack.question + 3))
        )
        return cls(ids, types, early, first, src, final, late, offer, keep)

    def inputs(self):
        return self.ids, self.types, self.early, self.first, self.gather, self.final

    def scatter(self, y):
        check(y.shape == (*self.final.shape, 2) and np.isfinite(y).all())
        out = np.zeros((*self.keep.shape, 2), "f")
        i, j = np.nonzero(self.final)
        out[i, self.late[i, j]] = y[i, j]
        return out

    def bill(self):
        a, b = self.first.sum(1), self.final.sum(1)
        c, d = self.first.shape[1], self.final.shape[1]
        return dict(
            first=a,
            last=b,
            token_layers=6 * (a + b),
            attention_pairs=6 * (a * a + b * b),
            padded_layers=np.full(len(a), 6 * (c + d), int),
            padded_pairs=np.full(len(a), 6 * (c * c + d * d), int),
        )

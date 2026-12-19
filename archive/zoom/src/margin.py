"""Conditional risk from a crop. Only pre-verification features enter the forecasts."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .beacon import require
from .native import extension
from .opportunity import fees
from .windows import Windows, positive

SCALES = (4, 8, 16)
SIMPLE = ("constant", "fraction", "answer", "box", "field")
TREES = ("base", "answer", "box", "field")
MODELS = (*SIMPLE, *("tree_" + k for k in TREES))
COLUMNS = {
    "constant": (),
    "fraction": (),
    "base": (),
    "answer": (0,),
    "box": (0, 1, 2, 3),
    "field": (0, 4, 5, 6),
}
PRICES = (0.0, *(2.0**k for k in range(-16, -5)))
MAIN = 1.0 / 4096


def pairs(logits, ptr):
    x = np.asarray(logits)
    p = np.asarray(ptr)
    require(
        x.ndim == 2
        and x.shape[1] >= 2
        and len(x) > 0
        and x.dtype.kind == "f"
        and p.ndim == 1
        and p.dtype.kind == "i"
        and len(p) > 1
        and p[0] == 0
        and p[-1] == len(x)
        and (p[1:] > p[:-1]).all()
        and np.isfinite(x[:, :2]).all(),
        "Invalid pointer observations",
    )
    return np.ascontiguousarray(x[:, :2], dtype="d"), np.ascontiguousarray(p, dtype=np.int64)


def coverage(x, p, requests, cap=30, temp=1.7, scales=SCALES):
    """Requests in paragraph order. Each row gives the paragraph, first and past-last token."""
    x, p = pairs(x, p)
    jobs = np.asarray(requests)
    require(
        jobs.dtype.kind == "i"
        and jobs.ndim == 2
        and jobs.shape[1] == 3
        and all(type(s) is int and 1 <= s <= 65536 for s in scales)
        and type(cap) is int
        and 1 <= cap <= 4096,
        "Invalid requested support",
    )
    out = extension("margin").coverage(x, p, jobs, cap, temp, scales)
    require(
        np.isfinite(out).all() and np.all(out[:, 1:] <= out[:, :1] + 1e-8), "Unsupported context"
    )
    return out


def direct(logits, left, r, cap=30, temp=1.7, scales=SCALES):
    """Independent enumeration. Inclusive endpoints i,j and a half-open crop."""
    z = np.asarray(logits, float)
    n = len(z)
    i, j = np.where(np.triu(np.tril(np.ones((n, n), bool), cap - 1)))
    prob = positive((z[i, 0] + z[j, 1]) / temp)
    inside = (i >= left) & (j < r)
    a = i[inside] - left
    b = r - 1 - j[inside]
    w = prob[inside]
    box = [np.sum(w[((a >= s) | (left == 0)) & ((b >= s) | (r == n))]) for s in scales]
    flow = []
    for s in scales:
        x = -np.expm1(-(a + 1.0) / s) if left else np.ones(len(a))
        y = -np.expm1(-(b + 1.0) / s) if r < n else np.ones(len(b))
        flow.append(np.sum(x * y * w))
    return np.array([w.sum(), *box, *flow])


@dataclass(frozen=True)
class Cuts:
    index: np.ndarray
    paid: np.ndarray
    spans: np.ndarray
    support: np.ndarray

    @property
    def same(self):
        return np.all(self.spans[:, :3] == self.spans[:, 3:4], axis=2)

    def inputs(self, view, sites=None):
        require(view in COLUMNS, "Unknown predictor")
        v = np.maximum(0.0, self.support[:, 3:4] - self.support[:, :3])[:, :, COLUMNS[view]]
        if sites is None:
            require(view in SIMPLE, "Missing visible features")
            if view == "constant":
                v = np.ones_like(self.paid[:, :3, None], dtype=float)
            if view == "fraction":
                sizes = np.diff(self.spans, axis=2)
                v = (sizes[:, 3:4] - sizes[:, :3]) / sizes[:, 3:4]
            return np.where(self.same[:, :, None], 0.0, v)
        require(
            view in TREES and sites.ndim == 2 and (self.index < len(sites)).all(),
            "Wrong local features",
        )
        a = sites[self.index]
        starts = self.spans[:, :3, 0]
        ends = self.spans[:, :3, 1]
        sizes = ends - starts
        full = self.spans[:, 3:4, 1]
        geom = np.stack(
            (starts, ends, full - ends, sizes, full - sizes, sizes / full, self.paid[:, :3]), -1
        )
        return np.concatenate(
            (np.broadcast_to(a[:, None], (*sizes.shape, a.shape[1])), geom, v), -1
        ).astype("f")


def plan(y, logits, ptr, index=None):
    """Resolve all crops at the requested addresses before buying any verifier result."""
    x, p = pairs(logits, ptr)
    n = len(y["question"]) * 8
    index = np.arange(n) if index is None else np.asarray(index)
    require(
        index.ndim == 1
        and index.dtype.kind == "i"
        and len(index) == len(p) - 1
        and (index >= 0).all()
        and (index < n).all()
        and np.array_equal(np.diff(p), y["lengths"].ravel()[index]),
        "Inconsistent paragraph lengths",
    )
    price = fees(y["lengths"], y["question"]).reshape(-1, 4)[index]
    sizes = price - y["question"][index // 8, None] - 3
    require(
        np.all(sizes >= np.minimum(30, np.diff(p))[:, None]),
        "Question too long for the available crops",
    )
    start = extension("margin").place(x, p, sizes[:, :3])
    for i in np.flatnonzero((start < 0).any(1)):
        law = Windows.posterior(x[p[i] : p[i + 1]], temp=1.7)
        for k in np.flatnonzero(start[i] < 0):
            start[i, k] = law.best(int(sizes[i, k]), 10, 1.0).start
    start = np.column_stack((start, np.zeros(len(start), int)))
    bounds = np.stack((start, start + sizes), -1)
    job = np.column_stack((np.repeat(np.arange(len(index)), 4), bounds.reshape(-1, 2)))
    mass = coverage(x, p, job).reshape(len(index), 4, -1)
    return Cuts(index, price, bounds, mass)


def mixture(x, y):
    """Least squares over nonnegative weights of total mass at most one."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    require(
        x.ndim == 2
        and y.shape == (len(x),)
        and len(x) > 0
        and 1 <= x.shape[1] <= 4
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and x.min() >= 0
        and x.max() <= 1
        and y.min() >= 0
        and y.max() <= 1,
        "Invalid calibration",
    )
    k = x.shape[1]
    result = np.zeros(k)
    minloss = y @ y
    for m in range(1, k + 1):
        for active in combinations(range(k), m):
            a = x[:, active]
            coef = np.linalg.lstsq(a, y, rcond=None)[0]
            slope = a[:, 1:] - a[:, :1]
            rest = np.linalg.lstsq(slope, y - a[:, 0], rcond=None)[0]
            for w in (coef, np.r_[1 - rest.sum(), rest]):
                if w.min() < -1e-10 or w.sum() > 1 + 1e-10:
                    continue
                w = np.maximum(0, w)
                w = w / max(1.0, w.sum())
                r = a @ w - y
                if r @ r < minloss:
                    minloss = r @ r
                    result = np.zeros(k)
                    result[list(active)] = w
    grad = (x.T @ (x @ result - y)) / len(y)
    # The directional derivative to every vertex is nonnegative iff globally optimal.
    require(grad @ result <= min(np.min(grad), 0) + 1e-10, "Failed minimum certificate")
    return result


def decide(harm, price, fee):
    h = np.asarray(harm, float)
    c = np.asarray(fee)
    require(
        h.ndim >= 2
        and h.shape[-1] == 3
        and c.shape == (*h.shape[:-1], 4)
        and np.isfinite(h).all()
        and h.min() >= 0
        and h.max() <= 1 + 1e-10
        and np.isfinite(c).all()
        and c.min() > 0
        and np.all(c[..., 1:] >= c[..., :-1])
        and price >= 0
        and np.isfinite(price),
        "Bad price or loss",
    )
    cost = price * c.astype(float)
    require(np.isfinite(cost).all(), "Token bill overflow")
    cost[..., :3] += h
    return 3 - np.argmin(cost[..., ::-1], axis=-1)

"""A single price order with neighboring-sentence complements and nested coverage bonuses."""

from dataclasses import dataclass

import numpy as np

from .accounts import field, objective


def local_order(group, cost, rate):
    """Sort within each node. A tied group is a single transaction."""
    order = np.lexsort((-rate, group))
    ids = group[order]
    z = rate[order]
    new = np.r_[True, (np.diff(ids) != 0) | (np.diff(z) != 0)]
    offsets = np.flatnonzero(new)
    labels = new.cumsum() - 1
    mass = np.add.reduceat(cost[order], offsets)
    node = ids[offsets]
    end = mass.cumsum()
    start = end - mass
    base = start[np.r_[True, np.diff(node) != 0]]
    return order, labels, offsets, node, mass, base, end - base[node]


@dataclass(frozen=True)
class Bonus:
    node: np.ndarray
    ptr: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def value(self, cost, selected):
        load = np.bincount(self.node[selected], weights=cost[selected], minlength=len(self.ptr) - 1)
        total = 0.0
        for j, k in enumerate(load):
            a, b = self.ptr[j : j + 2]
            total += np.interp(k, np.r_[0.0, self.x[a:b]], np.r_[0.0, self.y[a:b]])
        return total


def boost(cost, price, group, theta, tau):
    """Interpolate a concave coverage bonus at existing cumulative exposure knots."""
    if tau <= 0 or theta < 0 or not np.isfinite(theta + tau):
        raise ValueError("Invalid coverage reward")
    order, labels, offsets, node, mass, _, x = local_order(group, cost, price)
    y = -theta * tau * np.expm1(-x / tau)
    gain = (theta * tau) * np.exp(-(x - mass) / tau) * (-np.expm1(-mass / tau))
    slope = price[order[offsets]] + gain / mass
    ans = price.copy()
    ans[order] = slope[labels]
    if np.any((np.diff(slope) > 1e-10) & (np.diff(node) == 0)):
        raise ArithmeticError("Coverage lost concavity")
    ptr = np.r_[0, 1 + np.flatnonzero(np.diff(node)), len(node)]
    return ans, Bonus(group, ptr, x, y)


def valid_group(groups, n):
    x = np.asarray(groups)
    if (
        x.shape != (n,)
        or not np.issubdtype(x.dtype, np.integer)
        or x[0] != 0
        or not np.isin(np.diff(x), [0, 1]).all()
    ):
        raise ValueError("Expected consecutive nonempty regions")
    return x.astype(int)


@dataclass(frozen=True)
class Path:
    order: np.ndarray
    stop: np.ndarray
    exposure: np.ndarray
    price: np.ndarray
    gain: np.ndarray

    @classmethod
    def from_rate(cls, cost, rate, begin=0, end=None):
        """Return global sentence positions for an interval of the book."""
        n = len(cost)
        end = n if end is None else end
        if not (0 <= begin < end <= n) or len(rate) != n:
            raise ValueError("Invalid branch")
        order = begin + np.argsort(-rate[begin:end], kind="stable")
        decision = rate[order]
        stop = np.r_[0, np.flatnonzero(np.diff(decision)) + 1, len(order)]
        exposure = np.r_[0, cost[order].cumsum()[stop[1:] - 1]]
        price = decision[stop[:-1]]
        gain = np.r_[0.0, np.cumsum(np.diff(exposure) * price)]
        return cls(order, stop, exposure, price, gain)

    def cut(self, cap):
        if not isinstance(cap, (np.integer, int)) or cap < 0:
            raise ValueError("Expected nonnegative word cap")
        k = np.searchsorted(self.exposure, cap, side="right") - 1
        return k, self.order[: self.stop[k]]

    def bounds(self, cap):
        """Achieved reward and an upper bound on the best hard-cap reward."""
        k, _ = self.cut(cap)
        partial = (cap - self.exposure[k]) * self.price[k] if k < len(self.price) else 0.0
        return self.gain[k], self.gain[k] + partial


@dataclass
class Tree:
    costs: np.ndarray
    unary: np.ndarray
    links: np.ndarray
    rate: np.ndarray
    bonuses: list
    tiers: list

    def utility(self, visible):
        mask = np.zeros(len(self.costs), bool)
        mask[list(visible)] = True
        return objective(mask, self.unary, self.links) + sum(
            h.value(self.costs, mask) for h in self.bonuses
        )

    def path(self, begin=0, end=None):
        return Path.from_rate(self.costs, self.rate, begin, end)


def tree(cost, unary, links, levels):
    """Compile a laminar book field. Inputs must use disjoint adjacent leaf regions.
    Each level is a (region_ids, amplitude, word_scale) tuple from fine to coarse.
    """
    c = np.asarray(cost)
    b = np.asarray(unary, float)
    g = np.asarray(links, float)
    if (
        c.ndim != 1
        or not len(c)
        or c.dtype.kind not in "iu"
        or np.min(c) <= 0
        or b.shape != c.shape
        or g.shape != (len(b) - 1,)
        or (b < 0).any()
        or (g < 0).any()
        or not np.isfinite(b).all()
        or not np.isfinite(g).all()
    ):
        raise ValueError("Expected positive word counts and nonnegative credits")
    c = c.astype(np.int64)
    prev = None
    rate = field(c, b, g) if g.any() else b / c
    bonus = []
    tiers = [rate]
    for group, theta, tau in levels:
        ids = valid_group(group, len(c))
        boundary = np.diff(ids) != 0
        if prev is None:
            if g[boundary].any():
                raise ValueError("A complement crosses leaf regions")
        elif np.any(boundary & ~prev):
            raise ValueError("Regions must form a hierarchy")
        prev = boundary
        rate, h = boost(c, rate, ids, theta, tau)
        bonus.append(h)
        tiers.append(rate)
    return Tree(c, b, g, rate, bonus, tiers)


def regions(cost, section, size=384):
    if size <= 0:
        raise ValueError("Region sizes must be positive")
    c = np.asarray(cost)
    part = valid_group(section, len(c))
    start = np.cumsum(c) - c
    cluster = start[np.r_[True, np.diff(part) != 0]]
    rel = (start - cluster[part]) // size
    return np.r_[False, (np.diff(part) != 0) | (np.diff(rel) != 0)].cumsum().astype(int)


def credit(prediction, topic=0.5, weight=(0.3, 0.5, 0.2), offset=0.0):
    """Mix the two source-only estimates and stabilize relative units across books."""
    a = np.asarray(prediction)
    if a.ndim != 2 or a.shape[1] != 6 or not 0 <= topic <= 1:
        raise ValueError("Invalid credit estimates")
    v = np.maximum(a, 0.00001).reshape(len(a), 2, 3)
    y = v / np.maximum(np.mean(v, axis=0), 0.00001)
    x = (y[:, 0] * (1 - topic) + y[:, 1] * topic) @ np.asarray(weight)
    return np.maximum(x + offset, 0.0001)


def compile_story(
    cost, section, adj, score, cohere=0.12, breadth=0.5, spread=0.5, size=384, tau=56.0, penalty=3.0
):
    """Book then chapter prices. Adjacency rewards are local to the same scene."""
    leaf = regions(cost, section, size)
    link = (
        (np.diff(leaf) == 0)
        * (cohere * np.minimum(cost[:-1], cost[1:]))
        * (0.5 + np.minimum(2.0, adj))
    )
    unary = np.maximum(0.00001 * cost, score * cost - penalty)
    return tree(cost, unary, link, [(leaf, breadth, tau), (section, spread, 2 * tau)])

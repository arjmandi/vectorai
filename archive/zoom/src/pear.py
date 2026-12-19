"""Price the forecast survival of a legal answer and its supporting positions."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .pine import predict, visible
from .rowan import LIMIT, check
from .yew import METHODS

MENUS = ("all", "heat", "matched", "window", "uniform")
SIGNALS = ("legal", "attention", "separate")
ALPHAS = (0.0, 0.5, 2.0, 8.0)
PRICES = (0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1, 1.5, 2, 4)
CONTROLS = ("eight", "one", "selective", "independent")
FAMILIES = (*SIGNALS, "fixed")


def tail_mass(s, width=LIMIT):
    """Sum s[i:i+width] via a suffix and a prefix. Never subtract two similar masses."""
    p = np.asarray(s, float)
    check(p.ndim == 2 and p.shape[1] > 0 and type(width) is int and 0 < width <= 384)
    check(np.isfinite(p).all() and (p >= 0).all())
    n, m = p.shape
    x = np.zeros((n, (m + width - 1) // width + 1, width))
    x.reshape(n, -1)[:, :m] = p
    suffix = np.cumsum(x[:, :-1, ::-1], axis=2)[:, :, ::-1]
    suffix[:, :, 1:] += np.cumsum(x[:, 1:, :-1], axis=2)
    return suffix.reshape(n, -1)[:, :m]


def legal(a, b):
    check(a.shape == b.shape and a.ndim == 2)
    return (a * tail_mass(b)).sum(1)


def normalize(x):
    v = np.asarray(x, float)
    check(v.ndim == 3 and v.shape[-1] == 5 and np.isfinite(v).all() and (v >= 0).all())
    total = v.sum(1, keepdims=True)
    check(np.max(np.abs(total - 1)) < 0.002)
    return v / total


@dataclass(frozen=True)
class Evidence:
    exact: np.ndarray
    raw: np.ndarray
    impact: np.ndarray
    attention: np.ndarray
    work: np.ndarray

    def audit(self):
        shape = self.exact.shape
        check(len(shape) == 2 and shape[1] == len(METHODS))
        for a, b in [
            (self.exact, 1),
            (self.raw, 1),
            (self.impact, 1.25),
            (self.attention, 1.25),
            (self.work, 1),
        ]:
            check(
                a.shape == shape and np.isfinite(a).all() and a.min() >= 0 and a.max() <= b + 1e-10
            )
            check(np.all(a[:, :2] == (0 if b == 1.25 else 1)))
        check(np.all(self.work > 0))
        return self

    def utility(self, signal, alpha):
        check(signal in SIGNALS and alpha in ALPHAS)
        x = self.raw if signal == "separate" else self.exact
        z = self.attention if signal == "attention" else self.impact
        return x * np.exp(-alpha * z)

    def subset(self, indices):
        return Evidence(
            *(x[indices] for x in (self.exact, self.raw, self.impact, self.attention, self.work))
        )


def features(x, q, d, observe=None):
    """One block of candidate plans. None of the reader replies is an input."""
    n = len(d)
    mask = visible(d)
    check(
        q.shape == d.shape and q.dtype.kind in "iu" and q.min() > 0 and x.shape == (*mask.shape, 5)
    )
    check(not x[~mask].any())
    z = normalize(x)
    a, b, g, late, t = z.transpose(2, 0, 1)
    target = legal(a, b)
    shape = (n, len(METHODS))
    exact = np.ones(shape)
    raw = np.ones(shape)
    impact = np.zeros(shape)
    attention = np.zeros(shape)
    work = np.ones(shape)
    for k, (method, rate) in enumerate(METHODS):
        if rate == 1:
            if observe is not None:
                observe(k, mask, mask)
            continue
        cost = predict(x, d, method, rate)
        start = cost > 0
        final = cost == 2
        if observe is not None:
            observe(k, start, final)
        u = a * final
        v = b * final
        retained = legal(u, v)
        exact[:, k] = np.divide(retained, target, out=np.zeros(n), where=target > 0)
        raw[:, k] = u.sum(1) * v.sum(1)
        # Sum omitted probabilities directly. This handles arbitrarily small losses.
        impact[:, k] = (g * ~start).sum(1) + 0.25 * (late * ~final).sum(1)
        attention[:, k] = (t * ~start).sum(1) + 0.25 * (t * ~final).sum(1)
        work[:, k] = (2 * (q + 3) + cost.sum(1)) / (2 * (q + 3 + d))
    return Evidence(np.minimum(exact, 1), np.minimum(raw, 1), impact, attention, work).audit()


def candidates(menu):
    check(menu in MENUS)
    return [0] + [
        k for k, (name, rate) in enumerate(METHODS) if rate < 1 and (menu == "all" or menu == name)
    ]


def select(utility, cost, menu, price):
    ids = np.array(candidates(menu))
    check(
        utility.shape == cost.shape
        and utility.ndim == 2
        and utility.shape[1] == len(METHODS)
        and np.isfinite(price)
        and price >= 0
    )
    active = utility[:, ids] - price * cost[:, ids]
    tied = active == active.max(1, keepdims=True)
    decision = np.argmin(np.where(tied, cost[:, ids], np.inf), axis=1)
    return ids[decision].astype("u1")


@dataclass(frozen=True)
class Rule:
    kind: str
    menu: str = ""
    alpha: float = 0.0
    price: float = 0.0
    index: int = 0

    @property
    def tag(self):
        if self.kind in SIGNALS:
            return f"{self.kind}_{self.menu}_{self.alpha:g}_{self.price:g}"
        return f"fixed{self.index}" if self.kind == "fixed" else self.kind

    def choose(self, table):
        if self.kind in SIGNALS:
            return select(table.utility(self.kind, self.alpha), table.work, self.menu, self.price)
        check(
            (self.kind == "fixed" and 0 <= self.index < len(METHODS))
            or (self.kind in CONTROLS and self.index == 0)
        )
        return np.full(len(table.work), self.index, "u1")


def grid():
    policies = [Rule(k) for k in CONTROLS]
    policies.extend(Rule("fixed", index=j) for j in range(len(METHODS)))
    policies.extend(Rule(*args) for args in product(SIGNALS, MENUS, ALPHAS, PRICES))
    check(len(set(p.tag for p in policies)) == len(policies) == 795)
    return tuple(policies)

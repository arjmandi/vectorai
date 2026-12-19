"""Train an exact bilinear filter and conventional search heads on independent reader states."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .tamarind import DEPTHS, POOLS

RIDGE = (0.01, 0.1, 1)
TIMES = (0.003, 0.03, 0.3, 3)
SUPERVISION = ("teacher", "human", "both")
LEX = (0, 0.72, 1.44)
PAST = ("bm", "bge", "quant", "hybrid", "mixed", "prior")
K = 24


def norm(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    check(x.ndim == 2 and np.isfinite(length).all() and (length > 1e-12).all())
    return x / length


def center(x):
    mean = x.mean(axis=0)
    return mean, norm(x - mean)


def label_term(x, z, y):
    check(y.shape == (len(x),) and y.dtype.kind in "iu" and (y >= 0).all() and (y < len(z)).all())
    return x.T @ (z[y] - z.mean(axis=0)) / len(x)


def teacher_term(x, z, u, v):
    check(len(x) == len(u) and len(z) == len(v) and u.shape[1] == v.shape[1])
    return (x.T @ u / len(x)) @ (v.T @ z / len(z))


def moments(x, z, u, v, y):
    a = x.T @ x / len(x)
    b = z.T @ z / len(z)
    s = np.linalg.norm(a @ b)
    check(s > 1e-12)
    target = {}
    scale = {}
    for name, m in [("teacher", teacher_term(x, z, u, v)), ("human", label_term(x, z, y))]:
        size = np.linalg.norm(m)
        check(size > 1e-12)
        scale[name] = s / size
        target[name] = m * scale[name]
    target["both"] = 0.5 * (target["teacher"] + target["human"])
    return a, b, target, scale


@dataclass(frozen=True)
class Field:
    left: np.ndarray
    right: np.ndarray
    rate: np.ndarray
    start: np.ndarray
    ridge: float

    @classmethod
    def from_moments(cls, a, b, ridge=None):
        p = len(a)
        if ridge is None:
            ridge = 0.1 / p**2
        check(a.shape == b.shape == (p, p) and ridge > 0)
        check(np.allclose(a, a.T, atol=1e-13) and np.allclose(b, b.T, atol=1e-13))
        r, u = np.linalg.eigh(a)
        t, v = np.linalg.eigh(b)
        check(min(r.min(), t.min()) > -1e-10)
        rates = r.clip(0)[:, None] * t.clip(0) + ridge
        return cls(u, v, rates, u.T @ v, ridge)

    def coordinates(self, c, time):
        check(c.shape == self.rate.shape and np.isfinite(c).all() and time >= 0)
        h = self.left.T @ c @ self.right
        if np.isposinf(time):
            return h / self.rate
        e = -time * self.rate
        return np.exp(e) * self.start - np.expm1(e) * (h / self.rate)

    def solve(self, c, time):
        return self.left @ self.coordinates(c, time) @ self.right.T

    def audit(self, a, b, c, x, z):
        w = self.solve(c, np.inf)
        res = a @ w @ b + self.ridge * w - c
        relative = float(np.linalg.norm(res) / np.linalg.norm(c))
        check(relative < 1e-8)
        out = []
        for t in (0, *TIMES):
            time = t * len(w) ** 2
            g = self.coordinates(c, time)
            h = self.left @ g @ self.right.T
            direct = x @ h @ z.T
            separate = (x @ self.left) @ g @ (z @ self.right).T
            out.append(float(abs(direct - separate).max()))
            check(
                np.linalg.norm(h - w)
                <= np.exp(-time * self.ridge) * np.linalg.norm(np.eye(len(w)) - w) + 1e-8
            )
        check(max(out) < 1e-8)
        return dict(
            relative=relative,
            discrepancy=max(out),
            minimum=float(self.rate.min()),
            maximum=float(self.rate.max()),
            norm=float(np.linalg.norm(w)),
        )


@dataclass(frozen=True)
class Policy:
    depth: int
    pool: str
    head: str
    lex: float

    @property
    def name(self):
        if self.depth < 0:
            return f"past_{self.head}"
        return f"d{self.depth:02d}_{self.pool}_{self.head}_{self.lex:g}"

    @property
    def early(self):
        return self.head.startswith("time_")


def heads():
    yield "raw"
    yield "center"
    for alpha in RIDGE:
        yield f"predict_{alpha:g}"
    yield "labels"
    for kind in SUPERVISION:
        yield f"limit_{kind}"
        for t in TIMES:
            yield f"time_{kind}_{t:g}"


def menu():
    old = [Policy(-1, "none", name, 0) for name in PAST]
    return tuple(
        old + [Policy(d, p, h, w) for d in DEPTHS for p in POOLS for h in heads() for w in LEX]
    )


MENU = menu()
NAMES = tuple(p.name for p in MENU)


def regress(a, x, u, penalty):
    check(penalty > 0)
    return np.linalg.solve(a + np.eye(len(a)) * penalty / len(a), x.T @ u / len(x))


def train(x, z, u, v, y):
    """u,v are unit centered teacher rows on the fitting articles only."""
    p = x.shape[1]
    check(x.dtype == z.dtype == u.dtype == v.dtype == np.float64 and z.shape[1] == p)
    mu, x = center(x)
    nu, z = center(z)
    a, b, target, scale = moments(x, z, u, v, y)
    f = Field.from_moments(a, b)
    out = {"mu": mu, "nu": nu}
    for alpha in RIDGE:
        out[f"predict_{alpha:g}_q"] = regress(a, x, u, alpha)
        out[f"predict_{alpha:g}_d"] = regress(b, z, v, alpha)
    out["labels"] = regress(a, x, z[y], RIDGE[1])
    rows = []
    for kind in SUPERVISION:
        c = target[kind]
        stats = f.audit(a, b, c, x[:17], z[:19])
        rows.append(dict(kind=kind, teacher=scale["teacher"], human=scale["human"], **stats))
        out[f"limit_{kind}"] = f.solve(c, np.inf)
        for t in TIMES:
            out[f"time_{kind}_{t:g}"] = f.solve(c, t * p**2)
    check(all(np.isfinite(w).all() for w in out.values()))
    return out, rows


def predict(params, x, z):
    """Produce search vectors for two unmarked input arrays. No teacher at test time."""
    yield "raw", norm(x), norm(z)
    x = norm(x - params["mu"])
    z = norm(z - params["nu"])
    yield "center", x, z
    for name in list(heads())[2:]:
        if name.startswith("predict_"):
            yield name, norm(x @ params[name + "_q"]), norm(z @ params[name + "_d"])
        else:
            yield name, x @ params[name], z


def normalize_scores(s):
    check(s.ndim == 2 and np.isfinite(s).all())
    return (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 0.001)


def best(s, k=K):
    """Descending score then smaller document index, including ties across the kth address."""
    n, m = s.shape
    check(0 < k < m and np.isfinite(s).all())
    top = np.argpartition(-s, k, axis=1)[:, : k + 1].copy()
    cost = np.take_along_axis(s, top, axis=1)
    ordered = np.lexsort((top, -cost), axis=1)
    winner = np.take_along_axis(top, ordered, axis=1)
    row = np.arange(n)
    tie = s[row, winner[:, k - 1]] == s[row, winner[:, k]]
    if np.any(tie):
        winner[tie] = np.argsort(-s[tie], kind="stable", axis=1)[:, : k + 1]
    return winner[:, :k]

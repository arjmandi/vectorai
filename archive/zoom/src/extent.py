"""Learn conditional distributions of first arrivals for already ranked lists."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from sklearn.ensemble import ExtraTreesRegressor

from .allotment import path
from .data import key
from .reciprocal import Graph
from .reciprocal_view import Reading, logistic

BASE = 8
LAST = 512
BUDGET = np.arange(BASE, LAST + 1)
AT = np.array([4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512]) - 1
SEARCH = np.array([16, 32, 64, 128, 192, 256])
TIMES = (0.0, 0.03, 0.1, 0.3, 1.0)
POWERS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
OPTIONS = dict(field=TIMES, ordinary=TIMES, count=TIMES, mass=POWERS, independent=POWERS)
METHODS = (*OPTIONS, "raw", "next", "size")
SEED = 87692


def describe(z):
    p = z / z.sum()
    log = np.log(p)
    pos = np.sort(log)[::-1][AT]
    return np.r_[pos, pos[0] - pos[1:], -p @ log, p @ p, np.log(z.sum()), log.std()]


@dataclass
class Panel:
    book: np.ndarray
    ticket: np.ndarray
    features: np.ndarray
    mass: np.ndarray

    def select(self, mask):
        return Panel(*(a[mask] for a in vars(self).values()))


def inputs(x, y):
    """Apply the exact tie convention of the frozen single-step rule."""
    n = len(x.qs)
    addresses = []
    features = []
    mass = []
    for i, ids in enumerate(y["ids"]):
        g = Graph(logistic(y["marginal"][i]), logistic(y["linked"][i]))
        a = g.incoming()
        w = g.p + 16 * a
        rank = Reading(ids, np.log(w)).order(LAST)
        addresses.append(ids[rank])
        features.append(
            np.r_[
                len(w),
                y["count"][i],
                describe(w),
                describe(g.p),
                describe(a),
                g.outward()[: g.k],
                g.p[: g.k],
                a[: g.k],
            ]
        )
        # The normalizing constant includes all unretained positions.
        u = w[rank]
        mass.append(np.stack([u**p / (w**p).sum() for p in POWERS]))
    z = np.column_stack((x.summary(), features)).astype("f")
    if n != len(mass) or not np.isfinite(z).all():
        raise ValueError("Check request features")
    return Panel(
        np.full(n, x.book), np.asarray([key(q) for q in x.qs]), z, np.array(mass)
    ), np.array(addresses)


def combine(panels):
    return Panel(*(np.concatenate([getattr(p, k) for p in panels]) for k in vars(panels[0])))


def gains(rank):
    """Unit credit at the last source plus half credit uniformly over required sources."""
    if (
        rank.ndim != 2
        or rank.shape[1] != 4
        or rank.dtype.kind not in "ui"
        or not len(rank)
        or rank.min() < 0
        or rank.max() > LAST + 1
    ):
        raise ValueError("Invalid source ranks")
    h = (rank > 0).sum(1)
    if np.min(h) == 0 or not np.array_equal(rank > 0, np.arange(4)[None, :] < h[:, None]):
        raise ValueError("Noncontiguous requirements")
    index = np.arange(len(rank))
    m = np.zeros((len(rank), LAST + 2))
    m[index, rank.max(1)] = 1.0
    np.add.at(m, (index[:, None], rank), 0.5 / h[:, None])
    if not np.allclose(m[:, 1:].sum(1), 1.5, rtol=0.0, atol=1e-14):
        raise ArithmeticError("Lost mass")
    return m[:, 1:], h


def weights(model, train, test):
    """Each training example gets its share of each tree in which it is a leaf mate."""
    a = model.apply(train)
    b = model.apply(test)
    out = np.zeros((len(b), len(a)))
    for p, q in zip(a.T, b.T, strict=True):
        # A dense test-by-train comparison for each tree would be wasteful.
        sa = np.argsort(p, kind="stable")
        low = np.searchsorted(p[sa], q, "left")
        high = np.searchsorted(p[sa], q, "right")
        count = high - low
        if np.any(count <= 0):
            raise ArithmeticError("Empty partition")
        i = np.repeat(np.arange(len(b)), count)
        start = np.cumsum(count) - count
        j = sa[(low - start)[i] + np.arange(len(i))]
        out[i, j] += 1.0 / count[i]
    out /= a.shape[1]
    if np.max(abs(out.sum(1) - 1)) > 1e-12:
        raise ArithmeticError("Missing partition mass")
    return out


class Law:
    def __init__(self, source, rank, trees=160):
        income, h = gains(rank)
        p = np.mean(h == 4)
        one = np.eye(4)[h - 1]
        if not len(source) or len(source) != len(rank) or np.any(one.sum(0) == 0):
            raise ValueError("Every count must appear in training")
        cumulative = np.cumsum(income, axis=1)[:, AT]
        self.y = np.column_stack((one, cumulative, cumulative * one[:, [-1]]))
        self.model = ExtraTreesRegressor(
            n_estimators=trees,
            min_samples_leaf=6,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
            bootstrap=False,
        ).fit(source, self.y)
        self.x, self.one, self.income = source, one, income[:, BASE:LAST]
        self.factor = (1 + (np.arange(1, 5) == 4) / p) / 2
        self.by_class = (one.T @ self.income) / one.sum(0)[:, None]

    def read(self, test):
        a = weights(self.model, self.x, test)
        error = np.max(abs(a @ self.y - self.model.predict(test)))
        if error > 1e-11:
            raise ArithmeticError("Wrong conditional expectation operator")
        u = a @ self.one
        b = a * (self.one @ self.factor)[None, :]
        return Forecast(
            u,
            self.factor,
            b @ self.income,
            a @ self.income,
            (u * self.factor) @ self.by_class,
            float(error),
        )


def diffuse(income, radius):
    """A no-flux step on discretionary ranks, with conductance j(j+1)."""
    if (
        income.ndim != 2
        or min(income.shape) < 1
        or np.any(income < 0)
        or not np.isfinite(income).all()
        or not 0 <= radius <= 1
    ):
        raise ValueError("Check diffusion time and source")
    if not radius or income.shape[1] == 1:
        return income.copy()
    j = np.arange(BASE + 1, BASE + income.shape[1], dtype=float)
    c = radius**2 * j * (j + 1)
    band = np.stack((np.r_[0.0, -c], 1 + np.r_[c, 0.0] + np.r_[0.0, c], np.r_[-c, 0.0]))
    out = solve_banded((1, 1), band, income.T, check_finite=False).T
    if np.min(out) < 0 or not np.allclose(out.sum(1), income.sum(1), atol=2e-10, rtol=1e-10):
        raise ArithmeticError("Bad diffusion solve")
    return out


@dataclass
class Forecast:
    frequency: np.ndarray
    factor: np.ndarray
    field: np.ndarray
    ordinary: np.ndarray
    count: np.ndarray
    error: float

    def value(self, name, param, panel):
        h = np.arange(1, 5)
        if name == "size":
            v = (self.frequency @ h)[:, None] / BUDGET[None, 1:]
            # A common scale keeps the cumulative value in the scheduler's numerical range.
            return v.cumsum(1) / 4.0
        if name in ("independent", "mass"):
            mass = panel.mass[:, POWERS.index(param)].cumsum(1)
            if name == "independent":
                mass = sum(
                    (mass**k + 0.5 * mass) * self.factor[k - 1] * self.frequency[:, [k - 1]]
                    for k in h
                )
            return mass[:, BASE:] - mass[:, [BASE - 1]]
        a = self.field if name in ("next", "raw") else getattr(self, name)
        return diffuse(a, 0.0 if name == "raw" else param).cumsum(1)


def batches(panel, size):
    if not 1 <= size <= 1024:
        raise ValueError("Bad queue length")
    k = np.lexsort((panel.ticket, panel.book))
    for ix in np.split(k, np.flatnonzero(np.diff(panel.book[k])) + 1):
        for j in range(0, len(ix), size):
            yield ix[j : j + size]


def schedule(value, greedy=False):
    """One unit of work per place implies a feasible, nested result at every integer budget."""
    n, m = value.shape
    if n < 1 or m < 1 or not np.isfinite(value).all() or (np.diff(value, axis=1) < -1e-13).any():
        raise ValueError("Bad value menu")
    c = np.ones(value.shape, dtype="i")
    seq, _ = path(
        c, value, np.zeros(n, "i"), np.full(n, m, "i"), kind="density" if greedy else "pooled"
    )
    when = np.empty((n, m), dtype=np.int64)
    when[seq[:, 0], seq[:, 1]] = np.arange(n * m) // n
    if (np.diff(when, axis=1) < 0).any():
        raise ArithmeticError("Retraction")
    # Count the assignments between consecutive budgets without a full cubic broadcast.
    hist = np.bincount((when + m * np.arange(n)[:, None]).ravel(), minlength=n * m).reshape(n, m)
    out = np.column_stack((np.zeros(n, int), hist.cumsum(1)))
    if not np.array_equal(out.sum(0), n * np.arange(m + 1)):
        raise ArithmeticError("Unequal bills")
    return out


def allocate(panel, value, size=32, greedy=False):
    if value.shape != (len(panel.book), LAST - BASE):
        raise ValueError("Check value dimensions")
    out = np.zeros((len(value), len(BUDGET)), np.uint16)
    for k in batches(panel, size):
        out[k] = BASE + schedule(value[k], greedy)
    return out

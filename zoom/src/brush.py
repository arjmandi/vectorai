"""A bounded numerical gradient over the common observation path, with an antiderivative."""

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.special import expit

WIDTH = 32
MODELS = {"field": 32, "short": 8, "integral": 1, "isolated": 1}
SEEDS = (131, 431)
PROBE = np.array([0.015, 0.075, 0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.735, 0.85, 0.925, 0.985])


def basis(t, width):
    x = np.asarray(t, dtype=float)
    if (
        x.ndim != 1
        or not len(x)
        or not np.all((0 <= x) & (x <= 1))
        or not isinstance(width, int)
        or not 1 <= width <= 128
    ):
        raise ValueError("Check Bernstein basis")
    j = np.arange(width)
    return (
        np.array([comb(width - 1, int(i)) for i in j], float)
        * (x[:, None] ** j)
        * (1.0 - x[:, None]) ** (width - j - 1)
    )


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2, w / 2


def teachings():
    x, w = gauss(16)
    return np.r_[0.0, x, 1.0], np.r_[0.0, w, 0.0]


def features(prior, alone=False):
    p = np.asarray(prior, float)
    if (
        p.ndim != 2
        or p.shape[1] != WIDTH + 1
        or not len(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or np.max(abs(p.sum(1) - 1)) > 1e-10
    ):
        raise ValueError("Expect 32 priors and an outside probability")
    mass = p[:, :-1].copy()
    total = mass.sum(axis=1, keepdims=True)
    q = mass / np.where(total > 0, total, 1.0)
    log = np.log(np.maximum(q, 1e-16))
    local = [(log + np.log(WIDTH)) / 8, np.sqrt(q)]
    if not alone:
        ref = np.sort(log, axis=1)[:, ::-1]
        local.extend((log - ref[:, [j]]) / 6 for j in (0, 1, 2, 4, 9, 15, 31))
        context = (ref + np.log(WIDTH)) / 8
    else:
        context = np.empty((len(p), 0), float)
    return mass, np.stack(local, axis=2).astype("f"), context.astype("f")


@dataclass
class Drawing:
    rates: np.ndarray

    def integral(self):
        return self.rates.mean(-1)

    def gradient(self, t):
        b = basis(t, self.rates.shape[-1])
        return (self.rates @ b.T).transpose((0, 2, 1))

    def trajectory(self, t):
        k = self.rates.shape[-1]
        b = basis(t, k + 1)[:, 1:]
        return ((self.rates.cumsum(2) / k) @ b.T).transpose((0, 2, 1))


def silu(x):
    return x * expit(x)


class Artist:
    def __init__(self, mode, weights):
        if mode not in MODELS:
            raise ValueError("Invalid output family")
        self.mode = mode
        self.params = weights

    @classmethod
    def load(cls, mode, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(mode, dict(f))

    def draw(self, p):
        mass, position, pooled = features(p, self.mode == "isolated")

        def step(name, x):
            return x @ self.params[name + ".weight"].T + self.params[name + ".bias"]

        if self.mode != "isolated":
            glob = silu(step("context", pooled))
            position = np.concatenate(
                (
                    position,
                    np.broadcast_to(glob[:, None, :], (*position.shape[:2], glob.shape[-1])),
                ),
                axis=-1,
            )
        h = silu(step("first", position))
        h = silu(step("second", h))
        w = expit(step("head", h))
        return Drawing(mass[..., None] * w)


def artificial(n, hard=False, seed=847):
    g = np.random.default_rng(seed)
    q = []
    for i in range(n):
        if not hard:
            if i % 3 == 0:
                x = np.exp(-np.cumsum(g.exponential(g.uniform(0.03, 0.46), WIDTH)))
            elif i % 3 == 1:
                x = np.exp(g.normal(0, g.uniform(0.15, 4.0), WIDTH))
            else:
                x = g.dirichlet(np.full(WIDTH, g.uniform(0.2, 2.0)))
        else:
            if i % 4 == 0:
                x = np.ones(WIDTH)
            elif i % 4 == 1:
                x = np.exp(g.normal(0, 1e-8, WIDTH))
            elif i % 4 == 2:
                x = np.full(WIDTH, np.exp(-g.uniform(12.0, 60.0)))
                x[: g.integers(1, 9)] = 1
            else:
                x = np.repeat(np.exp(g.normal(0, g.uniform(0.4, 6.0), 8)), 4)
        g.shuffle(x)
        outside = g.uniform(0.001, 0.7)
        q.append(np.r_[x / x.sum() * (1 - outside), outside])
    return np.asarray(q)

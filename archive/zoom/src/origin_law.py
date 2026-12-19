"""Positive event probabilities and triangular updates on the original list of addresses."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

EPS = 1e-14


def events(logits, mesh=0):
    """Solve survival on unit intervals. A positive mesh uses that many Euler steps per item."""
    x = np.asarray(logits, "d")
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or type(mesh) is not int or mesh < 0:
        raise ValueError("Check hazard logits and mesh")
    rate = np.logaddexp(x, 0.0)
    if mesh:
        v = rate / mesh
        with np.errstate(divide="ignore"):
            rate = -mesh * np.log1p(-np.minimum(1, v))
    prior = np.zeros_like(x)
    prior[:, 1:] = np.cumsum(rate[:, :-1], axis=1)
    start = np.exp(-prior) * (-np.expm1(-rate))
    missing = np.exp(-prior[:, -1] - rate[:, -1])
    if not np.allclose(start.sum(1) + missing, 1, rtol=0, atol=2e-12):
        raise ArithmeticError("First-event mass did not sum to one")
    return start, missing


def before(a):
    s = np.zeros_like(a)
    s[:, 1:] = np.cumsum(a[:, :-1], axis=1)
    return s


def event_model(x, law="hazard", mesh=0):
    if law in ("prior", "hazard", "independent"):
        return events(x[law], mesh)[0]
    z = np.zeros_like(x["prior"], dtype="d")
    if law == "uniform":
        k = min(32, z.shape[1])
        z[:, :k] = 1 / k
    elif law == "first":
        z[:, 0] = 1.0
    else:
        raise ValueError("Invalid origin predictor")
    return z


def corrected(score, base, beta, limit):
    if (
        type(beta) not in (int, float)
        or not np.isfinite(beta)
        or beta <= 0
        or type(limit) not in (int, float)
        or not 0 <= limit < np.inf
    ):
        raise ValueError("Invalid conditional link")
    d = beta * (score - base)
    return expit(base + (np.clip(d, -limit, limit) if limit else d))


def logits(p):
    p = np.asarray(p, dtype="d")
    if not np.isfinite(p).all() or p.min() < -1e-12 or p.max() > 1 + 1e-12:
        raise ValueError("Invalid inclusion forecast")
    x = np.clip(p, EPS, 1 - EPS)
    return np.log(x) - np.log1p(-x)


def mixed(p, prior, alpha):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Invalid readout")
    if not alpha:
        return prior.astype("d", copy=False)
    return (1 - alpha) * prior + alpha * logits(p)


@dataclass(frozen=True)
class Recipe:
    law: str = "hazard"
    model: str = "link"
    depth: int = 32
    beta: float = 1.0
    limit: float = 0.0
    alpha: float = 1.0

    def __post_init__(self):
        if (
            self.law not in ("prior", "hazard", "independent", "uniform", "first")
            or self.model not in ("prior", "independent", "later", "given", "link", "pooled")
            or type(self.depth) is not int
            or not 0 <= self.depth <= 512
            or (self.depth > 0) != (self.model in ("given", "link"))
        ):
            raise ValueError("Invalid conditional family")
        if not (0 <= self.alpha <= 1 and 0 < self.beta <= 16 and 0 <= self.limit < np.inf):
            raise ValueError("Invalid strength or range")

    @property
    def simple(self):
        return self.model in ("prior", "independent", "later")

    @classmethod
    def load(cls, obs):
        return cls(**{k: obs[k] for k in ("law", "model", "depth", "beta", "limit", "alpha")})


def grid(x, a, model, beta, limit, depths):
    z = x["later"].astype("d")
    center = expit(z)
    p = a + before(a) * center
    if (
        not depths
        or min(depths) < 0
        or max(depths) > z.shape[1]
        or a.shape != z.shape
        or not np.isfinite(z).all()
    ):
        raise ValueError("Check conditional addresses")
    if max(depths) > 0:
        scores = x[model]
        if (
            scores.ndim != 3
            or scores.shape[1] < max(depths)
            or scores.shape[2] != z.shape[1]
            or len(scores) != len(z)
        ):
            raise ValueError("Missing connection forecasts")
    last = 0
    for end in sorted(set(depths)):
        if end > last:
            # Work in blocks to avoid a full n by M by M array of probabilities.
            for i in range(last, end, 4):
                stop = min(end, i + 4)
                y = corrected(scores[:, i:stop], z[:, None, :], beta, limit)
                delta = y - center[:, None, :]
                active = np.arange(z.shape[1])[None, :] > np.arange(i, stop)[:, None]
                delta *= active
                p += np.einsum("ni,nij->nj", a[:, i:stop], delta, optimize=False)
            last = end
        yield end, p.copy()


def evaluate(x, spec, mesh=0):
    if spec.simple:
        return x[spec.model].astype("d")
    a = event_model(x, spec.law, mesh)
    p = next(grid(x, a, spec.model, spec.beta, spec.limit, [spec.depth]))[1]
    return mixed(p, x["prior"].astype("d"), spec.alpha)

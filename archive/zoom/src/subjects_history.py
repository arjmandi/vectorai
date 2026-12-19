"""Causal predictions in a dictionary. The public state contains no query or reply."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .native import extension

PRIOR = 0.25
DRIFT = 0.01
TOL = 1.0e-10
TEMPERATURE = (0.75, 1.0, 1.5)
PSEUDO = (1, 5, 20)
SIZE = 5
NAMES = ("names", "shared", "cold", "last", "mean", "posterior", "set", "single", "broken")
VARIANTS = tuple((k, c) for k in NAMES for c in (PSEUDO if k in ("mean", "posterior") else (0,)))


@dataclass
class Path:
    prior: np.ndarray
    weight: np.ndarray
    target: np.ndarray
    steps: np.ndarray

    @property
    def error(self):
        return np.max(np.abs(self.prior[1:] - self.target), axis=1)


def project(p, size=SIZE, single=False, noise=PRIOR, drift=DRIFT, tol=TOL):
    """The first row of the prior is uniform. Row i+1 uses observations through i."""
    obj = Path(*extension("subjects").run(p, size, noise, drift, single, tol))
    if not single and np.max(obj.error) > 1.01 * tol:
        raise ArithmeticError("Incorrect projection")
    if np.max(np.abs(obj.prior.sum(1) - size)) > 1.0e-9:
        raise ArithmeticError("Lost probability")
    return obj


def update(p, frequency):
    x = p * (PRIOR + (1.0 - PRIOR) * p.shape[-1] * frequency)
    return x / x.sum(axis=-1, keepdims=True)


def learned(p, mass, feedback):
    """Record the prediction before updating counts."""
    if p.ndim != 2 or not (mass > 0):
        raise ValueError("Check prior")
    n = p.shape[-1]
    result = np.empty_like(p, dtype=float)
    count = np.full(n, mass / n)
    for r, observation in enumerate(p):
        result[r] = update(observation, count / (r + mass))
        count += result[r] if feedback else observation
    result[0] = p[0]
    return result


def subject_stream(p, trace=False):
    """Cold, finite memory, and unconstrained estimates of an evolving prior."""
    p = np.asarray(p, "d")
    exact = project(p)
    approximate = project(p, single=True)
    uniform = np.full_like(p[0], 1.0 / p.shape[-1])
    prior = exact.prior[:-1] / SIZE
    pred = {
        ("cold", 0): p,
        ("last", 0): update(p, np.vstack([uniform, p[:-1]])),
        ("set", 0): update(p, prior),
        ("broken", 0): update(p, np.roll(prior, p.shape[-1] // 2, axis=1)),
        ("single", 0): update(p, approximate.prior[:-1] / SIZE),
    }
    for k in ("mean", "posterior"):
        for c in PSEUDO:
            pred[k, c] = learned(p, c, k == "posterior")
    for x in pred.values():
        np.testing.assert_allclose(x[0], p[0], rtol=0, atol=2e-15)
        x[0] = p[0]
        if (
            x.shape != p.shape
            or not np.isfinite(x).all()
            or x.min() < 0
            or np.abs(x.sum(1) - 1.0).max() > 2e-12
        ):
            raise ArithmeticError("Invalid prediction")
    if trace:
        return pred, exact, approximate
    return pred


def book(panel, temp, order):
    """Each call starts a separate history for a new book."""
    n = len(panel["recurring"])
    if (
        temp not in TEMPERATURE
        or order.shape != (n,)
        or order.dtype.kind not in "ui"
        or not np.array_equal(np.sort(order), np.arange(n))
    ):
        raise ValueError("Check requests")
    p = softmax(panel["recurring"][order] / temp, axis=1)
    pred, full, single = subject_stream(p, True)
    restore = np.argsort(order)
    out = {k: v[restore] for k, v in pred.items()}
    for k in ("names", "shared"):
        out[k, 0] = softmax(panel[k] / temp, axis=1)
    if set(out) != set(VARIANTS):
        raise ValueError("Incomplete history table")
    stats = dict(
        temperature=temp,
        n=n,
        iterations=full.steps.mean(),
        peak=full.steps.max(),
        error=full.error.max(),
        approx=single.error.max(),
        mean_error=single.error.mean(),
        last=full.prior[-1].max(),
        single_last=single.prior[-1].max(),
    )
    return out, stats


def lift(unpriced, membership, predicted):
    """Return log likelihood ratios for many subject estimates of a single query."""
    z = np.asarray(unpriced, "d")
    m = np.ascontiguousarray(membership, "d")
    p = np.asarray(predicted, "d")
    if (
        z.ndim != 1
        or m.ndim != 2
        or p.ndim != 2
        or m.shape != (p.shape[1], len(z))
        or p.min() < 0
        or not np.all(np.abs(p.sum(1) - 1.0) < 2e-10)
        or not np.all((m == 0) | (m == 1))
    ):
        raise ValueError("Check observed term indicators")
    vocabulary_mass = m @ softmax(z / 2.0)
    w = p / (vocabulary_mass + 0.01)
    value = w @ m + 0.01 * w.sum(axis=1, keepdims=True)
    if not np.isfinite(value).all() or (value <= 0).any():
        raise ArithmeticError("Invalid passage factor")
    return np.log(0.15 + 0.85 * value)


def address(panel, forecast, table):
    """Lift any nonempty collection of predictions into paragraph coordinates once."""
    if table not in ("exact", "loose") or not forecast:
        raise ValueError("Pass at least one estimate")
    keys = list(forecast)
    p = np.stack(list(forecast.values()), axis=1)
    mask = panel[table]
    z = panel["base0"]
    if mask.shape != (*z.shape, (p.shape[-1] + 7) // 8) or len(p) != len(z):
        raise ValueError("Changed addresses")
    out = np.empty((len(keys), *z.shape), "d")
    for r in range(len(z)):
        m = np.unpackbits(mask[r], axis=-1, count=p.shape[-1]).T
        out[:, r, :] = lift(z[r], m, p[r])
    return dict(zip(keys, out, strict=True))

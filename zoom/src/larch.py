"""Learn the value of one more passage from the signed changes it made in training."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from .cedar import MAX, PRICES
from .guten import check

SOURCES = ("held", "all")
FEATURES = ("local", "context")
MODES = ("balanced", "raw")
WIDTHS = (0.25, 0.5, 1.0, 0.0)  # zero denotes the uniform limit
FEES = (0.0, *PRICES, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0, 2.0, 3.0)
FAMILIES = ("option", "next", "terminal", "error", "batch", "twice")
TOL = 1e-10


@dataclass(frozen=True)
class Field:
    source: str
    features: str
    mode: str
    width: float

    def __post_init__(self):
        check(self.source in SOURCES and self.features in FEATURES)
        check(self.mode in MODES and self.width in WIDTHS)

    @property
    def name(self):
        scale = f"{self.width:g}" if self.width else "uniform"
        return "_".join((self.source, self.features, self.mode, scale))


@dataclass(frozen=True)
class Rule:
    field: Field
    family: str
    first: bool
    price: float

    def __post_init__(self):
        check(self.family in FAMILIES and isinstance(self.first, bool) and self.price in FEES)

    @property
    def name(self):
        return f"{self.field.name}_{self.family}_{int(self.first)}_{self.price:g}"


FIELDS = [Field(*v) for v in product(SOURCES, FEATURES, MODES, WIDTHS)]
RULES = [Rule(*v) for v in product(FIELDS, FAMILIES, (False, True), FEES)]
LOOKUP = {p.name: p for p in RULES}


def features(name, prior, known):
    """No argument here can carry a future answer or a reference label."""
    s, t = np.asarray(prior, "d"), np.asarray(known, "d")
    check(s.ndim == t.ndim == 2 and len(s) == len(t) and s.shape[1] > MAX)
    k = t.shape[1]
    check(0 <= k < MAX and name in FEATURES and np.isfinite(t).all())
    check((s[:, :-1] >= s[:, 1:]).all() and np.isfinite(s).all())
    current = np.column_stack((t, s[:, k:]))
    top = -np.sort(-current, axis=1)
    lead, second = top[:, :2].T
    new = s[:, k]
    basic = (lead, new, lead - second, (current >= lead[:, None] - 2).sum(1) - 1)
    if name == "local":
        return np.column_stack(basic)
    cols = [*basic, s[:, 0], s[:, 0] - s[:, 1], lead - new, new - s[:, k + 1]]
    cols.extend((s[:, 0] - s[:, 3], new - s[:, -1], new - s[:, min(k + 3, s.shape[1] - 1)]))
    if k:
        paid = t.max(1)
        cols.extend(
            (
                paid,
                paid - new,
                t[:, 0],
                t[:, -1] - s[:, k - 1],
                np.mean(t - s[:, :k], axis=1),
                t.argmax(1),
            )
        )
    for scale in (0.5, 1.0):
        w = np.exp((current - lead[:, None]) / scale)
        p = w / w.sum(1, keepdims=True)
        cols.extend((p.max(1), (p * p).sum(1), p[:, k], p[:, k:].sum(1)))
    return np.column_stack(cols)


def balance(kernel):
    """Symmetric diagonal scaling. Inputs are Gaussian Gram matrices with unit diagonal."""
    a = np.asarray(kernel, "d")
    check(a.ndim == 2 and a.shape[0] == a.shape[1] > 0 and np.isfinite(a).all())
    check((a >= 0).all() and np.array_equal(a, a.T) and (a.diagonal() == 1).all())
    d = 1 / np.sqrt(a.sum(1))
    for j in range(128):
        mass = d * (a @ d)
        if np.max(np.abs(mass - 1)) < 1e-12:
            return d, j
        d /= np.sqrt(mass)
    raise ArithmeticError("symmetric scaling did not converge")


@dataclass(frozen=True)
class Kernel:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    log_weight: np.ndarray
    width: float

    def at(self, x):
        check(x.ndim == 2 and x.shape[1] == len(self.mean) and np.isfinite(x).all())
        if self.width == 0:
            return np.full((len(x), len(self.centers)), 1.0 / len(self.centers))
        z = np.clip((x - self.mean) / self.scale, -4, 4)
        distance = cdist(z, self.centers, "sqeuclidean")
        distance *= -0.5 / (self.width**2 * z.shape[1])
        distance += self.log_weight
        distance -= distance.max(1, keepdims=True)
        np.exp(distance, out=distance)
        distance /= distance.sum(1, keepdims=True)
        check(np.isfinite(distance).all())
        return distance


def fit_kernel(x, width, mode):
    x = np.asarray(x, "d")
    check(x.ndim == 2 and min(x.shape) > 0 and np.isfinite(x).all())
    check(width in WIDTHS and mode in MODES)
    mu = x.mean(0)
    scale = np.where(np.ptp(x, axis=0) < 1e-12, 1.0, x.std(0))
    check((scale > 0).all())
    z = np.clip((x - mu) / scale, -4, 4)
    d, it = np.ones(len(x)), 0
    if mode == "balanced" and width:
        g = cdist(z, z, "sqeuclidean")
        g *= -0.5 / (width**2 * z.shape[1])
        d, it = balance(np.exp(g))
    kernel = Kernel(mu, scale, z, np.log(d), width)
    w = kernel.at(x)
    check(np.max(np.abs(w.sum(1) - 1)) <= 1e-12)
    if mode == "balanced":
        check(np.max(np.abs(w.sum(0) - 1)) <= 1e-9)
    return kernel, it, w


def backup(p, change, later, fees):
    """Targets for the query smoother, and backward-induction values on the training support."""
    check(p.shape == (len(change), len(change)) and later.shape == (len(change), len(fees)))
    target = change[:, None] + later
    value = np.maximum(0, p @ target - fees)
    return target, value


@dataclass(frozen=True)
class Layer:
    kernel: Kernel
    targets: np.ndarray  # N x (all prices, expected current deficit, signed future changes)

    def evaluate(self, x):
        return self.kernel.at(x) @ self.targets


def train(field, prior, replies, counts):
    n = len(prior)
    check(isinstance(field, Field))
    check(
        counts.shape == (n, MAX + 1)
        and np.isfinite(counts).all()
        and (counts >= 0).all()
        and (counts <= 3).all()
    )
    check(prior.shape == replies.shape and n > 0)
    layers, log = [], []
    y = np.asarray(counts, "d")
    fees = np.asarray(FEES)
    later = np.zeros((n, len(fees)))
    forced = np.zeros(n)
    for k in reversed(range(MAX)):
        x = features(field.features, prior, replies[:, :k])
        kernel, iterations, w = fit_kernel(x, field.width, field.mode)
        delta = y[:, k + 1] - y[:, k]
        target, later = backup(w, delta, later, fees)
        check((np.diff(later, axis=1) <= 1e-11).all())
        layer = Layer(
            kernel, np.column_stack((target, 3 - y[:, k], y[:, k + 1 :] - y[:, k : k + 1]))
        )
        layers.append(layer)
        forced = w @ (delta + forced)
        actual = np.mean(y[:, -1] - y[:, k])
        drift = forced.mean() - actual
        if field.mode == "balanced":
            check(abs(drift) <= 1e-9)
        log.append(
            dict(
                field=field.name,
                depth=k,
                source=field.source,
                mode=field.mode,
                features=field.features,
                width=field.width,
                sample=n,
                coordinates=x.shape[1],
                iterations=iterations,
                column=np.max(np.abs(w.sum(0) - 1)),
                hold=np.trace(w) / n,
                neighbors=np.mean(1 / (w * w).sum(1)),
                actual=actual,
                forecast=forced.mean(),
                drift=drift,
                option=later[:, 0].mean(),
                upper=later[:, -1].max(),
            )
        )
    return layers[::-1], log[::-1]


def best_batch(gains, prices, first=False):
    """Tie priority is the shortest permitted prefix. Zero denotes stopping."""
    check(gains.ndim == 2 and gains.shape[1] > 0 and prices.ndim == 1)
    values = gains[:, :, None] - np.arange(1, gains.shape[1] + 1)[None, :, None] * prices
    if not first:
        values = np.concatenate([np.zeros((len(gains), 1, len(prices))), values], axis=1)
    best = values.max(1, keepdims=True)
    return (values >= best - TOL).argmax(1).astype("i4") + int(first)


def decide(family, first, k, v, indices):
    """Return additional counts in rows, price settings in columns."""
    check(family in FAMILIES and 0 <= k < MAX and v.shape[1] == len(FEES) + 1 + MAX - k)
    check(indices.ndim == 1 and (indices >= 0).all() and (indices < len(FEES)).all())
    fees = np.asarray(FEES)[indices]
    must = k == 0 and first
    gains = v[:, len(FEES) + 1 :]
    if family in ("batch", "twice"):
        if k >= (1 if family == "batch" else 2):
            return np.zeros((len(v), len(fees)), "i4")
        counts = best_batch(gains, fees, must)
        if family == "twice" and not k:
            return np.minimum(counts, 1)
        return counts
    if must:
        return np.ones((len(v), len(fees)), "i4")
    if family == "option":
        forecast = v[:, indices]
    elif family == "terminal":
        forecast = gains[:, -1:] / (MAX - k)
    elif family == "error":
        forecast = v[:, len(FEES) : len(FEES) + 1] / (MAX - k)
    else:
        forecast = gains[:, :1]
    return (forecast > fees + TOL).astype("i4")


class Planner:
    def __init__(self, rule, layers):
        check(isinstance(rule, Rule) and len(layers) == MAX)
        self.rule = rule
        self.layers = layers
        self.indices = np.array([FEES.index(rule.price)])

    def __call__(self, prior, known):
        rule = self.rule
        k = known.shape[1]
        if rule.family == "batch" and k or rule.family == "twice" and k > 1:
            return np.zeros(len(prior), "i4")
        if rule.first and not k and rule.family != "batch":
            return np.ones(len(prior), "i4")
        x = features(rule.field.features, prior, known)
        v = self.layers[k].evaluate(x)
        return decide(rule.family, rule.first, k, v, self.indices)[:, 0]


def surface(field, layers, prior, replies):
    """Offline counterfactual values. At each depth only the corresponding prefix is used."""
    return [
        layer.evaluate(features(field.features, prior, replies[:, :k]))
        for k, layer in enumerate(layers)
    ]


def simulate(family, first, layers):
    """Vectorized replay at all prices, with at most eight inspections."""
    check(len(layers) == MAX)
    n = np.zeros((len(layers[0]), len(FEES)), "i4")
    rounds = np.zeros_like(n)
    indices = np.arange(len(FEES))
    for k, item in enumerate(layers):
        if (family == "batch" and k) or (family == "twice" and k > 1):
            break
        demand = decide(family, first, k, item, indices)
        work = np.where(n == k, demand, 0)
        n += work
        rounds += work > 0
    check((n <= MAX).all() and (n >= int(first)).all())
    check((np.diff(n, axis=1) <= 0).all() and (rounds <= n).all())
    return n, rounds

"""Reproducible laws, independent binary endpoint check and analytic boundary layer."""

import numpy as np

from .scatter import gauss
from .strips_depth import logistic

SIZES = (512, 2048, 8192, 32768, 65536, 262144, 1048576)
LAWS = ("random", "close", "symmetric")
METHODS = ("circuit", "initial", "five", "sinc", "fast_five", "fast_sinc")
SEED = 64481


def make(name, n):
    if name not in LAWS or not 1 <= n <= 1048576:
        raise ValueError("Check synthetic input")
    if name == "symmetric":
        return (
            np.full(n, 0.5),
            np.ones(n),
            np.tile([0.0, 2.0], (n, 1)),
            np.full((n, 2), 0.5),
            np.zeros(n, bool),
        )
    rng = np.random.default_rng(SEED + n)
    q = rng.uniform(0.02, 0.50, n)
    v = rng.random((n, 2))
    t = rng.random(n)
    if name == "close":
        v = (v - 0.5) * 2e-5 + np.array([0.5, 1.5])
        t = 0.5 + 2e-5 * (t - 0.5)
    p = np.column_stack([t, 1.0 - t])
    return q, (v * p).sum(1), v, p, np.zeros(n, bool)


def endpoint(values, factors):
    """Integral of one minus the survivor product over descending strips."""
    order = np.argsort(-values, kind="stable")
    h = values[order]
    heights = -np.diff(h, append=0.0)
    return float(np.sum(heights * (-np.expm1(np.cumsum(np.log(factors[order]))))))


def external(args):
    q, a, v, p, fixed = args
    if v.shape != (len(q), 2) or fixed.any() or not np.all((q > 0) & (q < 1)):
        raise ValueError("Binary experiment only")
    high = (v[:, 1] > v[:, 0]).astype(int)
    row = np.arange(len(q))
    factor = 1.0 - q * p[row, high]
    both = np.empty_like(p)
    both[row, high] = factor
    both[row, 1 - high] = (1.0 - q) / factor
    return endpoint(a, 1.0 - q), endpoint(v.ravel(), both.ravel())


def analytic(n, t):
    t = np.asarray(t, dtype=float)
    a = np.log1p(-t / 4)
    b = np.log(0.5 + t / 4)
    path = 2.0 - np.exp(n * a) - np.exp(n * b)
    rate = (n / 4.0) * (np.exp((n - 1) * a) - np.exp((n - 1) * b))
    return path, rate


def resolution():
    curves = []
    experiments = []
    grid = logistic()
    scales = (1, 2, 5, 10, 20, 40, 80, 160)
    for n in SIZES:
        y, _ = analytic(n, [0.0, 1.0])
        gain = y[1] - y[0]
        if n in (512, 8192):
            ts = np.r_[0.0, np.logspace(-10, 0, 161)]
            val, g = analytic(n, ts)
            curves.extend(
                dict(n=n, t=t, value=v, price=f, progress=(v - y[0]) / gain)
                for t, v, f in zip(ts, val, g, strict=True)
            )
        for order in (*scales, 0):
            x, w = gauss(order) if order else (grid.t, grid.weights)
            _, g = analytic(n, x)
            estimate = float(np.dot(w, g))
            experiments.append(
                dict(
                    n=n,
                    method="gauss" if order else "sinc",
                    nodes=len(x),
                    first=x[0],
                    exact=gain,
                    estimate=estimate,
                    absolute=abs(estimate - gain),
                    error_per_site=abs(estimate - gain) / n,
                )
            )
    return curves, experiments

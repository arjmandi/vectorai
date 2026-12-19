"""Conditional maximum likelihood over a different chapter set for each description."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .glimpse_read import CAPS, DIRECT, FLOOR, LOCATION, STAGES, WIDTH, centered
from .portrait import ensure

PENALTIES = (0.0003, 0.003, 0.03)
LIMIT = 320


def weights(right, n):
    counts = np.bincount(right, minlength=n)
    ensure(len(counts) == n and (counts > 0).all())
    return (1.0 / n) / counts[right]


@dataclass
class Panel:
    begin: np.ndarray
    label: np.ndarray
    mass: np.ndarray
    owner: np.ndarray

    @classmethod
    def from_groups(cls, labels, numbers):
        p = []
        m = []
        y = []
        for z, n in zip(labels, numbers, strict=True):
            p.append(np.full(len(z), n, dtype=int))
            m.append(weights(z, n) / len(numbers))
            y.append(z)
        width = np.concatenate(p)
        begin = np.cumsum(width) - width
        return cls(
            begin,
            begin + np.concatenate(y),
            np.concatenate(m),
            np.repeat(np.arange(len(width)), width),
        )

    def loss(self, score):
        start = self.begin
        base = np.maximum.reduceat(score, start)
        exp = np.exp(score - base[self.owner])
        norm = np.add.reduceat(exp, start)
        v = self.mass @ (np.log(norm) + base - score[self.label])
        derivative = exp * ((self.mass / norm)[self.owner])
        derivative[self.label] -= self.mass
        return float(v), derivative


def optimize(panel, features, penalty, init=None):
    ensure(features.ndim == 2 and len(features) == len(panel.owner) and penalty > 0.0)

    def objective(w):
        loss, g = panel.loss(features @ w)
        return loss + 0.5 * penalty * (w @ w), g @ features + penalty * w

    if init is None:
        init = np.zeros(features.shape[1])
    fit = minimize(
        objective,
        init,
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=5e-11, gtol=5e-7, maxiter=LIMIT, maxcor=14),
    )
    ensure(np.isfinite(fit.x).all() and np.isfinite(fit.fun))
    return fit.x, dict(
        converged=int(fit.success),
        status=fit.status,
        iterations=fit.nit,
        evals=fit.nfev,
        loss=fit.fun,
        gradient=np.max(abs(fit.jac)),
    )


def design(panel, raw, mode):
    a, b = STAGES[mode]
    ensure(len(raw) == len(panel.owner) and raw.shape[1] == WIDTH)
    counts = np.diff(np.r_[panel.begin, len(raw)])
    measure = panel.mass / counts
    f = raw[:, a:b]
    x = f - (np.add.reduceat(f, panel.begin, axis=0) / counts[:, None])[panel.owner]
    v = np.add.reduceat(x * x, panel.begin, axis=0)
    scale = np.maximum(np.sqrt(measure @ v), FLOOR)
    relative = np.maximum(np.sqrt(v / counts[:, None]), FLOOR)
    return np.ascontiguousarray(
        np.concatenate((x / scale, x / relative[panel.owner]), axis=1)
    ), scale


def model(w, scale):
    u, v = w.reshape(2, -1)
    return np.ascontiguousarray(np.stack((u / scale, v)))


def name(mode, j):
    return mode + str(j)


def evaluate(x, mode, params=None, reverse=False):
    """The first two axes of x are query and scheduled limit."""
    ensure(x.ndim == 4 and x.shape[1] == len(CAPS))
    if mode in DIRECT:
        return x[:, :, :, DIRECT.index(mode)]
    a, b = STAGES[mode]
    y = x[:, :, :, a:b]
    nq, levels, n, w = y.shape
    ensure(w == b - a and params.shape == (levels, 2, w))
    left, right = centered(y.reshape(nq * levels, n, w))
    if reverse:
        ensure(mode == "order" and a == 0)
        left[:, :, LOCATION:] *= -1.0
        right[:, :, LOCATION:] *= -1.0
    v = np.einsum("qsnk,sk->qsn", left.reshape(y.shape), params[:, 0])
    v += np.einsum("qsnk,sk->qsn", right.reshape(y.shape), params[:, 1])
    ensure(np.isfinite(v).all())
    return v

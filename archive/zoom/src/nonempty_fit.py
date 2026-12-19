"""Conditional maximum likelihood of a complete evidence set under a binary chain."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .native import extension

MODES = ("all", "mentioned", "ordinary", "solo", "pair", "near")
PENALTIES = (1, 16, 128)


def law(x, k, ptr, tangent=None):
    if tangent is None:
        return extension("nonempty").law(x, k, ptr)
    return extension("nonempty").flow(x, k, ptr, *tangent)


def edge_count(mode, d):
    if mode not in MODES:
        raise ValueError("Invalid fit")
    return {"ordinary": d, "near": d, "pair": 1}.get(mode, 0)


def menu():
    return [f"{mode}_{a}" for mode in MODES for a in PENALTIES]


def classification(code):
    mode = code.split("_")[0]
    if mode in ("all", "mentioned"):
        return "direct"
    if mode == "ordinary":
        return "ordinary"
    return "independent" if mode == "solo" else "conditional"


@dataclass
class Sample:
    x: np.ndarray
    k: np.ndarray
    cuts: np.ndarray
    y: np.ndarray
    edge: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def loss(self, beta, mode, lam):
        x, k, y = self.x, self.k, self.y
        d = x.shape[1]
        m = edge_count(mode, k.shape[1])
        if len(beta) != 1 + d + m:
            raise ValueError("Invalid coefficient count")
        b = beta[1 : d + 1]
        a = beta[d + 1 :]
        t = x @ b + beta[0]
        if mode in ("all", "mentioned"):
            val = np.logaddexp(0.0, t).sum() - t @ y
            residual = expit(t) - y
            tail = np.empty(0)
        else:
            link = k[:, :m] @ a if m else np.zeros(len(y))
            pred, z = law(t, link, self.cuts)
            branch = int(mode == "ordinary")
            val = z[branch].sum() - (t @ y + link @ self.edge)
            residual = pred[2 * branch] - y
            tail = k[:, :m].T @ (pred[2 * branch + 1] - self.edge)
        g = np.r_[residual.sum(), x.T @ residual, tail]
        g[1:] += lam * beta[1:]
        return float(val + 0.5 * lam * (beta[1:] @ beta[1:])), g


def training(features, marked, docs, all_pairs):
    u = features
    keep = np.repeat(np.asarray(docs, bool), u.topics)
    y = marked.ravel()[u.flat].astype(float)
    if not all_pairs:
        keep &= np.maximum.reduceat(y, u.cuts[:-1]) > 0
    delta = np.diff(u.cuts)
    index = np.repeat(keep, delta)
    cuts = np.r_[0, delta[keep].cumsum()]
    x = u.x[index]
    k = u.k[index]
    y = y[index]
    if not len(y) or not np.isfinite(x).all():
        raise ValueError("Invalid fit")
    mu = x.mean(0)
    scale = x.std(0)
    scale[scale < 1.0e-7] = 1.0
    x -= mu
    x /= scale
    edge = np.roll(y, 1) * y
    edge[cuts[:-1]] = 0.0
    return Sample(x, k, cuts, y, edge, mu, scale)


def fit(sample, code):
    name, a = code.split("_")
    d = sample.x.shape[1]
    m = edge_count(name, sample.k.shape[1])
    start = np.zeros(1 + d + m)
    start[0] = np.log((sample.y.sum() + 0.5) / (len(sample.y) - sample.y.sum() + 0.5))
    sol = minimize(
        sample.loss,
        start,
        method="L-BFGS-B",
        args=(name, float(a)),
        jac=True,
        bounds=[(None, None)] * (1 + d) + [(0.0, None)] * m,
        options={"maxiter": 180, "ftol": 1.0e-10, "gtol": 2.0e-5, "maxcor": 16, "maxls": 45},
    )
    if not np.isfinite(sol.fun) or not np.isfinite(sol.x).all():
        raise ArithmeticError("Nonfinite optimizer output")
    beta = sol.x[1 : 1 + d] / sample.scale
    intercept = sol.x[0] - sample.mean @ beta
    pars = dict(
        offset=float(intercept), weight=beta.tolist(), edge=sol.x[1 + d :].tolist(), code=code
    )
    log = dict(
        loss=sol.fun,
        iterations=sol.nit,
        converged=int(sol.success),
        status=sol.status,
        calls=sol.nfev,
        beta=np.linalg.norm(beta),
        interaction=float(sum(pars["edge"])),
    )
    return pars, log


def score(features, spec):
    gamma = np.array(spec["edge"])
    unary = features.x @ np.array(spec["weight"]) + spec["offset"]
    return unary, features.k[:, : len(gamma)] @ gamma if len(gamma) else np.zeros(len(unary))


def paths(features, spec):
    unary, edge = score(features, spec)
    return law(unary, edge, features.cuts)

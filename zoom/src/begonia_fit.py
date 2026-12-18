"""An external offer makes a decision between two particular answers."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax

from .begonia import FAMILIES, features
from .guten import check
from .lavender_fit import SEED, normalized

METHODS = ("binary", "ternary", "pair", "group", "shuffle")
TREES = ("two", "three")
WIDTHS = dict(binary=1, ternary=3, pair=2, group=2, shuffle=2, two=1, three=3)


@dataclass(frozen=True)
class Fit:
    method: str
    setting: int
    form: str

    @property
    def tag(self):
        return f"{self.form}_{self.method}_{self.setting}"

    @property
    def width(self):
        return WIDTHS[self.method]


def menu():
    r = []
    for f in FAMILIES:
        r.extend(Fit(k, rho, f) for k in METHODS for rho in (1, 10))
        r.extend(Fit(k, t, f) for k in TREES for t in (32, 96))
    check(len(set(r)) == len(r) == 42)
    return r


@dataclass(frozen=True)
class Terms:
    use: np.ndarray
    column: np.ndarray
    sign: np.ndarray
    cluster: np.ndarray | None

    @classmethod
    def make(cls, y, g=None):
        check(np.isin(y, [-1, 0, 1, 2]).all())
        i, j = np.where((y[:, None] == np.arange(2)) | (y[:, None] == 2))
        sign = np.where(y[i] == 2, -1.0, 1.0)
        return cls(i, j, sign, None if g is None else g[i])

    def risk(self, r):
        """One unit of loss per pair or log of one plus a sum of violations per group."""
        x = self.sign * r[self.use, self.column]
        if self.cluster is None:
            value = np.logaddexp(x, 0.0).sum()
            derivative = expit(x)
        else:
            g = self.cluster
            peak = np.zeros(g.max() + 1)
            np.maximum.at(peak, g, x)
            active = np.exp(x - peak[g])
            den = np.exp(-peak) + np.bincount(g, weights=active, minlength=len(peak))
            value = (peak + np.log(den)).sum()
            derivative = active / den[g]
        grad = np.zeros_like(r, dtype=float)
        grad[self.use, self.column] = self.sign * derivative
        return value, grad


def objective(x, y, key, rho):
    k = WIDTHS[key]
    keep = y.y >= 0
    target = y.y[keep]
    a = x[keep]
    check(a.ndim == 2 and (a[:, -1] == 1).all() and len(a) > 0)
    if k == 1:
        truth = (target == 2).astype(float)[:, None]
    elif k == 2:
        ids = {"group": y.same, "shuffle": y.random, "pair": None}[key]
        pairs = Terms.make(target, None if ids is None else ids[keep])
    else:
        truth = np.eye(3)[target]

    def fun(t):
        theta = t.reshape(a.shape[1], k)
        r = a @ theta
        if k == 1:
            v = (np.logaddexp(r, 0.0) - r * truth).sum()
            e = expit(r) - truth
        elif k == 2:
            v, e = pairs.risk(r)
        else:
            s = log_softmax(r, axis=1)
            v = -(s * truth).sum()
            e = np.exp(s) - truth
        g = (a.T @ e) / len(a)
        g[:-1] += rho * theta[:-1]
        return v / len(a) + rho * (theta[:-1] ** 2).sum() / 2, g.ravel()

    return fun


def linear(x, y, spec):
    dim = spec.width * x.shape[1]
    result = minimize(
        objective(x, y, spec.method, spec.setting / 100),
        np.zeros(dim),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=420, ftol=1e-10, gtol=2e-6, maxcor=14),
    )
    theta = result.x.reshape(x.shape[-1], spec.width)
    norm = float(np.max(np.abs(result.jac)))
    check(result.success and np.isfinite(theta).all(), (spec, result.message, norm))
    return theta, dict(
        steps=result.nit, value=result.fun, norm=norm, sha=sha256(theta.tobytes()).hexdigest()
    )


def tree(x, y, spec):
    import lightgbm as lgb

    use = y.y >= 0
    params = dict(
        num_leaves=12,
        min_data_in_leaf=36,
        learning_rate=0.05,
        lambda_l2=2.0,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_threads=1,
    )
    if spec.width == 1:
        params.update(objective="binary")
        target = (y.y[use] == 2).astype(int)
    else:
        params.update(objective="multiclass", num_class=3)
        target = y.y[use]
    model = lgb.train(params, lgb.Dataset(x[use, :-1], label=target), num_boost_round=spec.setting)
    s = model.model_to_string()
    return s, dict(
        steps=model.current_iteration(), value="", norm="", sha=sha256(s.encode()).hexdigest()
    )


def flatten(source, form, train):
    x = features(source, form)
    if train:
        x = x[:, 1:]
    return x.reshape(-1, x.shape[-1]).astype(float)


def design(x, center, scale):
    return np.column_stack(((x - center) / scale, np.ones(len(x))))


def train(raw, y):
    output = {}
    receipts = []
    for f in FAMILIES:
        x = flatten(raw, f, True)
        a, b = normalized(x)
        x = design(x, a, b)
        output[f + "_center"] = a
        output[f + "_scale"] = b
        for spec in (m for m in menu() if m.form == f):
            method = linear if spec.method in METHODS else tree
            weights, meta = method(x, y, spec)
            output[spec.tag] = weights
            receipts.append(dict(tag=spec.tag, width=x.shape[-1] - 1, **meta))
            print(spec.tag, meta["steps"], meta["norm"], flush=True)
        del x
    return output, receipts


def predict(raw, weights):
    import lightgbm as lgb

    for f in FAMILIES:
        x = design(flatten(raw, f, False), weights[f + "_center"], weights[f + "_scale"])
        for spec in (m for m in menu() if m.form == f):
            w = weights[spec.tag]
            if spec.method in METHODS:
                z = np.einsum("nk,ka->na", x, w, optimize=False)
            else:
                model = lgb.Booster(model_str=str(w))
                z = model.predict(x[:, :-1], raw_score=True, num_threads=1)
            z = z.reshape(len(raw["words"]), 4, spec.width)
            same = np.diff(raw["words"], axis=1) == 0
            check(np.isfinite(z).all() and (np.diff(z, axis=1)[same] == 0).all())
            yield spec, z
        del x

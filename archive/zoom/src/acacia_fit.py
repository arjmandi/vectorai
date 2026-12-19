"""Twelve direct probability forecasters, estimated with equal total weight per question."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .acacia_features import PANEL
from .acacia_flow import Q
from .guten import check
from .tamarind import fingerprint

RIDGE = (0.01, 0.1)
LOGIT = (0.001, 0.01)


def sample(ptr):
    lengths = np.diff(ptr)
    check(ptr[0] == 0 and (lengths > 0).all())
    return np.repeat(1.0 / lengths, lengths)


def objective(b, x, y, w, rho):
    z = x @ b
    loss = w @ (np.logaddexp(0.0, z) - y * z) + 0.5 * rho * (b[:-1] @ b[:-1])
    grad = x.T @ (w * (expit(z) - y))
    grad[:-1] += rho * b[:-1]
    return loss, grad


def transform(x, center, scale):
    return np.column_stack(((x - center) / scale, np.ones(len(x))))


@dataclass
class Model:
    center: np.ndarray
    scale: np.ndarray
    params: np.ndarray
    booster: object

    def predict(self, x, prior):
        z = transform(x, self.center, self.scale) @ self.params
        a = np.clip(z[:, :2], 0, 1)
        b = expit(z[:, 2:])
        trees = [self.booster.predict(x, num_iteration=d, num_threads=1) for d in (64, 160)]
        learned = np.column_stack([a, b, *trees])
        out = np.column_stack([prior, learned, learned.mean(1)])
        out[x[:, 0] == 0] = 0
        check(out.shape == (len(x), len(PANEL)) and np.isfinite(out).all())
        check(out.min() >= 0 and out.max() <= 1)
        return np.rint(out * Q).astype("i")


def train(datasets, truth, indices):
    import lightgbm as lgb

    x = np.vstack([datasets[j][2] for j in indices])
    y = np.concatenate([truth[j] for j in indices]).astype("d")
    cost = np.concatenate([sample(datasets[j][1]) for j in indices])
    check(np.isclose(cost.sum(), 30 * len(indices)) and y.min() == 0 and y.max() == 1)
    w = cost / cost.sum()
    center = w @ x.astype("d")
    sd = np.sqrt(w @ ((x - center) ** 2))
    scale = np.where(sd > 1.0e-10, sd, 1.0)
    z = transform(x, center, scale)
    left = z.T * w
    gram = left @ z
    rhs = left @ y
    reg = np.eye(len(rhs))
    reg[-1, -1] = 0.0
    beta = [np.linalg.solve(gram + rate * reg, rhs) for rate in RIDGE]
    del left
    logs = []
    for rho in LOGIT:
        r = minimize(
            objective,
            np.zeros(z.shape[1]),
            args=(z, y, w, rho),
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=1.0e-11, gtol=1.0e-7, maxiter=800, maxls=40),
        )
        check(r.success and np.isfinite(r.x).all() and r.fun <= np.log(2) + 1.0e-9)
        logs.append((int(r.nit), float(r.fun), float(np.abs(r.jac).max())))
        beta.append(r.x)
    params = np.column_stack(beta)
    del z
    config = dict(
        objective="binary",
        num_leaves=12,
        min_data_in_leaf=128,
        learning_rate=0.05,
        lambda_l2=2.0,
        deterministic=True,
        force_col_wise=True,
        seed=860233,
        verbosity=-1,
        num_threads=1,
    )
    booster = lgb.train(
        config, lgb.Dataset(x, label=y, weight=cost / cost.mean()), num_boost_round=160
    )
    sha = sha256(booster.model_to_string().encode()).hexdigest()
    stats = dict(
        books=len(indices),
        n=30 * len(indices),
        rows=len(x),
        hits=int(y.sum()),
        features=x.shape[1],
        steps1=logs[0][0],
        steps2=logs[1][0],
        loss1=logs[0][1],
        loss2=logs[1][1],
        gradient1=logs[0][2],
        gradient2=logs[1][2],
        parameters=fingerprint(center, scale, params),
        trees=sha,
    )
    return Model(center, scale, params, booster), stats


def losses(p, y, ptr):
    check(len(p) == len(y) == ptr[-1])
    delta = (p.astype("d") / Q - y[:, None]) ** 2
    return np.add.reduceat(delta, ptr[:-1], axis=0) / np.diff(ptr)[:, None]


def selection(costs):
    check(costs.shape == (480, len(PANEL)) and np.isfinite(costs).all() and costs.min() >= 0)
    mean = costs.mean(0)
    k = int(mean.argmin())
    return [
        dict(name=label, index=i, loss=mean[i], n=len(costs), selected=int(i == k))
        for i, label in enumerate(PANEL)
    ]

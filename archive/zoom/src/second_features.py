"""Calibrated first-wave probabilities and a direct predictor of conditional gains."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .second_offer import direct, strength


def features(a, schedule, first, opened):
    x = direct(a)[0]
    loc = schedule.index, schedule.lead
    charge = schedule.prices[loc[0], first.width - 1]
    length = a["lengths"][loc]
    size = charge - a["question"] - 3
    x = np.column_stack(
        [x, first.width, charge, size, length - size, size / length, schedule.mask[loc]]
    )
    if opened:
        u = first.reply
        begin, end = u[:, 0], u[:, 1]
        left, right = a["starts"][loc], a["ends"][loc]
        overlap = np.maximum(0, np.minimum(end, right) - np.maximum(begin, left))
        union = np.maximum(end, right) - np.minimum(begin, left)
        raw = strength(u)
        x = np.column_stack(
            [
                x,
                u[:, 2:5],
                raw,
                np.maximum(0, raw - 12),
                np.minimum(0, raw),
                end - begin,
                begin - left,
                end - right,
                (begin == left),
                (end == right),
                first.code,
                overlap / union,
                (overlap > 0),
                raw * a["head"][loc][:, 2],
            ]
        )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite visible data")
    return x.astype("f")


def logistic(x, target, penalty=32.0):
    """Fit soft labels by binomial cross-entropy, including an unpenalized intercept."""
    a = np.asarray(x, "d")
    y = np.asarray(target, "d")
    if (
        y.ndim != 1
        or len(y) != len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(y).all()
        or y.min() < 0
        or y.max() > 1
        or not 0 < y.mean() < 1
        or not penalty > 0
    ):
        raise ValueError("Invalid training input")
    center = a.mean(0)
    scale = np.maximum(0.01, a.std(0))
    u = np.column_stack([np.ones(len(y)), (a - center) / scale])

    def obj(b):
        z = u @ b
        regularizer = penalty * np.r_[0.0, b[1:]]
        return (np.logaddexp(0.0, z) - z * y).sum() + 0.5 * b @ regularizer, u.T @ (
            expit(z) - y
        ) + regularizer

    opt = minimize(
        obj,
        np.zeros(u.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 2e-12},
    )
    if not opt.success:
        raise ArithmeticError(opt.message)
    w = opt.x[1:] / scale
    return np.r_[opt.x[0] - center @ w, w]


def posterior(x, coef):
    v = np.asarray(coef, "d")
    if v.shape != (2, x.shape[1] + 1):
        raise ValueError("Incompatible coefficients")
    return expit(np.asarray(x, "d") @ v[:, 1:].T + v[:, 0])


class Transfer:
    def __init__(self, home, name):
        from catboost import CatBoostRegressor

        self.reg = CatBoostRegressor().load_model(str(home / (name + ".cbm")))
        with np.load(home / (name + ".npz")) as f:
            self.center = f["center"]
            self.basis = f["basis"]
            self.shape = f["shape"].tolist()

    def estimate(self, x):
        p = self.reg.predict(x, thread_count=1)
        return (p @ self.basis + self.center).reshape(len(x), *self.shape)

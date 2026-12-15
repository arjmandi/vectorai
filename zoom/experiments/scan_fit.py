"""Learn the source distribution and value of actions after a censored address prediction."""

import time

import numpy as np
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.data import OUT
from src.paid_spans import DEPTH, WIDTH
from src.scan_budget import distribution, fields, passages, training

from .common import write
from .value_read import Calls

BASE = OUT / "scans"
MODEL = BASE / "value.cbm"
COEF = BASE / "source.npy"


def fit(x, j):
    def objective(c):
        scores = np.column_stack([x @ c, np.zeros(len(x))])
        loss = logsumexp(scores, axis=1) - scores[np.arange(len(x)), j]
        err = distribution(x, c)
        err[np.arange(len(x)), j] -= 1
        g = (x * err[:, :8, None]).sum((0, 1)) + c
        return float(loss.sum() + 0.5 * c @ c), g

    model = minimize(
        objective,
        np.zeros(x.shape[2]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1.0e-12),
    )
    if not model.success:
        raise ArithmeticError(model.message)
    return model.x, float(model.fun), model.nit, float(abs(model.jac).max())


def train_source(c):
    a = c.a
    x = passages(a["prior"], a["lengths"], a["question"])
    start = time.perf_counter()
    actual = c.gold
    if np.any(actual.sum(1) > 1):
        raise ValueError("This test expects at most one marked source")
    j = np.where(actual.any(1), actual.argmax(1), 8)
    coef, d, n, g = fit(x, j)
    np.save(COEF, coef)
    return dict(
        name="source",
        samples=len(x),
        features=x.shape[-1],
        outputs=1,
        epochs=n,
        seconds=time.perf_counter() - start,
        criterion=d,
        gradient=g,
        bytes=COEF.stat().st_size,
    )


def labels(c, order, top, count):
    a = c.a
    x = a["prior"] + 2 * a["head"][:, :, 2]
    strength = c.raw[:, :, :, 2] - 0.5 * c.raw[:, :, :, 3]
    grade = c.outcome(top, np.zeros(c.n, "i"))
    index = np.arange(c.n)[:, None]
    outcomes = []
    for depth, w in zip(DEPTH[1:], WIDTH[1:], strict=True):
        # During training copy the deepest available smaller action onto unavailable columns.
        # Missing columns are hard-masked from the objective of the deployed buyer.
        best = np.maximum(1, np.minimum(count, depth))
        active = np.arange(8)[None, :] < best[:, None]
        s = (x + 1.5 * strength[:, :, w - 1])[index, order]
        winner = order[c.index, np.where(active, s, -np.inf).argmax(1)]
        assert (winner < count).all()
        row = c.outcome(winner, np.full(c.n, w))
        outcomes.append(row[:, 1:3] - grade[:, 1:3])
    return np.column_stack(outcomes)


def train_values(c):
    start = time.perf_counter()
    a = c.a
    p, d, q = a["prior"], a["lengths"], a["question"]
    xs, ys = [], []
    for k in range(1, 9):
        count = np.full(c.n, k, "i")
        z, cost, order, top, _ = fields(p, a["head"], d, q, count)
        xs.append(training(z, p, d, q, count))
        ys.append(labels(c, order, top, count))
    x, y = np.concatenate(xs), np.concatenate(ys)
    model = CatBoostRegressor(
        loss_function="MultiRMSE",
        iterations=195,
        depth=5,
        learning_rate=0.062,
        l2_leaf_reg=12.0,
        random_seed=7793,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        border_count=64,
    )
    model.fit(x, y)
    model.save_model(str(MODEL))
    return dict(
        name="verification",
        samples=len(x),
        features=x.shape[-1],
        outputs=y.shape[1],
        epochs=195,
        seconds=time.perf_counter() - start,
        criterion=model.best_score_["learn"]["MultiRMSE"],
        gradient=None,
        bytes=MODEL.stat().st_size,
    )


def learned():
    return dict(scan=CatBoostRegressor().load_model(str(MODEL)), coef=np.load(COEF))


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    data = Calls("tune")
    a = train_source(data)
    print(a, flush=True)
    b = train_values(data)
    print(b, flush=True)
    write("scan_fit", [a, b])

"""Conditional accuracy of the current proposal. No observed paid answers."""

from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .caraway_rank import params
from .guten import check
from .pansy import FOLDS, INPUTS, KINDS, PROFILES, SEED, tag

RIDGE = 0.01
TINY = 1e-5
CONFIGS = tuple(product(PROFILES, INPUTS, KINDS))
NAMES = ("raw", "agreement", "constant_local", "constant_all", *("_".join(x) for x in CONFIGS))
DEFAULT = "local_both_prior"


def folds(cluster):
    check(np.array_equal(np.unique(cluster), np.arange(48)))
    f = np.random.default_rng(SEED).permutation(48) % FOLDS
    return f[cluster]


def matrix(t, m, name):
    x = t["scores"][m]
    y = t["language"][m]
    if name == "both":
        return np.column_stack((x, y))
    check(name in INPUTS[:2])
    return x if name == "scores" else y


def offset(prev):
    return logit(np.clip(prev, TINY, 1 - TINY))


def error(b, x, y, prior):
    z = x @ b[1:] + b[0] + prior
    e = (expit(z) - y) / len(y)
    v = (np.logaddexp(z, 0) - z * y).mean() + RIDGE * (b[1:] @ b[1:]) / 2
    return v, np.r_[e.sum(), e @ x + RIDGE * b[1:]]


def calibrate(x, y, prior):
    check(np.min(y) >= 0 and np.max(y) <= 1 and 0 < np.mean(y) < 1 and np.isfinite(prior).all())
    b = np.zeros(x.shape[1] + 1)
    result = minimize(
        error,
        b,
        args=(x, y, prior),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=320, ftol=1e-14, gtol=1e-8, maxls=40, maxcor=14),
    )
    check(result.success and np.abs(result.jac).max() < 2e-6 and np.isfinite(result.x).all())
    return result.x, dict(
        steps=result.nit, max_gradient=float(np.abs(result.jac).max()), coefficients=tag(result.x)
    )


def compute(train, labels, baseline, val, baseval, kind):
    center = np.mean(train, axis=0)
    spread = np.std(train, axis=0)
    scale = np.where(spread > 1e-8, spread, 1.0)

    def standard(x):
        return np.clip((x - center) / scale, -5, 5)

    x = standard(train)
    z = standard(val)
    if kind == "boost":
        import lightgbm as lgb

        options = params()
        options["objective"] = "cross_entropy"
        model = lgb.train(options, lgb.Dataset(x, label=labels), num_boost_round=60)
        report = dict(
            steps=model.current_iteration(),
            max_gradient=0.0,
            coefficients=tag(np.frombuffer(model.model_to_string().encode(), dtype="u1")),
        )

        def predict(u, v):
            return model.predict(u, num_threads=1)
    else:
        check(kind in ("plain", "prior"))
        b, report = calibrate(x, labels, offset(baseline) if kind == "prior" else np.zeros(len(x)))

        def predict(u, v):
            return expit(u @ b[1:] + b[0] + (offset(v) if kind == "prior" else 0))

    p = predict(z, baseval)
    check(np.all(np.isfinite(p)) and (p >= 0).all() and (p <= 1).all())
    indices = np.linspace(0, len(z) - 1, 5, dtype=int)
    alone = np.array([predict(standard(val[j : j + 1]), baseval[j : j + 1])[0] for j in indices])
    delta = float(np.max(np.abs(p[indices] - alone)))
    check(delta < 1e-10)
    return p, dict(**report, isolated_error=delta)


def learn(fitting, testing, pair, allocation, stage, m):
    y, right = pair
    base = fitting["raw"][m]
    dest = testing["raw"][m]
    n = len(dest)
    out = np.full((len(NAMES), n), np.nan)
    out[0] = dest
    out[1] = 1 - testing["disagreement"][m]
    trials = []
    for block in range(FOLDS) if stage == "tune" else (-1,):
        train = allocation != block
        test = ~train if block >= 0 else np.ones(n, bool)
        check(train.sum() > 0 and test.sum() > 0)
        if stage == "tune":
            check(not (test & train).any())
        for h, scope in enumerate(PROFILES):
            use = train & right if scope == "local" else train
            out[2 + h, test] = np.mean(y[use])
            for inputs in INPUTS:
                x = matrix(fitting, m, inputs)[use]
                z = matrix(testing, m, inputs)[test]
                for kind in KINDS:
                    k = NAMES.index("_".join((scope, inputs, kind)))
                    prediction, desc = compute(x, y[use], base[use], z, dest[test], kind)
                    out[k, test] = prediction
                    trials.append(
                        dict(
                            block=block,
                            model=NAMES[k],
                            questions=int(use.sum()),
                            issued=int(test.sum()),
                            dimensions=x.shape[1],
                            **desc,
                        )
                    )
    check(np.isfinite(out).all() and np.min(out) >= -1e-10 and np.max(out) <= 1 + 1e-10)
    return np.clip(out, 0, 1), trials

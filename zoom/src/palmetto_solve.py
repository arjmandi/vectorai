"""Matched ridge, logit, group, boosted, and quadratic-kernel estimators."""

import hashlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .guten import check
from .lavender_fit import affine, boosted, normalized, optimum, ordinary
from .palmetto import BLENDS, FORMS, WHOLE, factor, observe, sequence
from .palmetto_options import KERNEL, LOGIT, RIDGE, TREES, Spec
from .tamarind import fingerprint

BLOCK = 256


def quadratic(x, y):
    h = x @ y.T / x.shape[1]
    return h + h * h


def kernel_fit(x, supervision, query):
    """Use a centered kernel, equivalent to freeing the intercept in primal ridge."""
    check(x.shape[1] == query.shape[1] == WHOLE)
    keep = supervision.y >= 0
    z = x[keep]
    truth = np.eye(3)[supervision.y[keep]]
    average = truth.mean(0)
    k = quadratic(z, z)
    row = k.mean(0)
    grand = row.mean()
    k -= row[None, :]
    k -= row[:, None]
    k += grand
    models = []
    for rate in KERNEL:
        k.flat[:: len(k) + 1] += rate * len(k)
        beta = cho_solve(cho_factor(k, lower=True), truth - average)
        check(np.allclose(k @ beta, truth - average, atol=1.0e-7, rtol=0))
        k.flat[:: len(k) + 1] -= rate * len(k)
        models.append(beta)
    del k
    b = np.column_stack(models)
    out = np.empty((len(query), len(KERNEL), 3))
    for j in range(0, len(query), BLOCK):
        q = quadratic(query[j : j + BLOCK], z)
        q -= q.mean(1, keepdims=True)
        q -= row[None, :]
        q += grand
        out[j : j + len(q)] = (q @ b).reshape(-1, len(KERNEL), 3) + average
    for j, m in enumerate(models):
        yield KERNEL[j], out[:, j].copy(), fingerprint(z, row, average, m)


def logrecord(spec, scaling, sha, result=None):
    return dict(
        name=spec.tag,
        scaling=scaling,
        parameters=sha,
        iterated=int(result is not None),
        success=int(result is None or result.success),
        steps=0 if result is None else int(result.nit),
        status=0 if result is None else int(result.status),
        loss=0.0 if result is None else float(result.fun),
        gradient=0.0 if result is None else float(np.max(np.abs(result.jac))),
    )


def flat(x, words, form, train):
    q = sequence(x, words, form)
    if train:
        q = q[:, 1:]
    return q.reshape(-1, q.shape[-1])


def results(x, q, train_words, query_words, blend, form, scales, truth):
    a = flat(x, train_words, form, True)
    lo, sd = normalized(a)
    linear = affine(a, lo, sd)
    del a
    z = np.empty((len(q) * 4, linear.shape[1]), float)
    for i in range(0, len(q), BLOCK):
        view = flat(q[i : i + BLOCK], query_words[i : i + BLOCK], form, False)
        z[4 * i : 4 * i + len(view)] = affine(view, lo, sd)
    transform = fingerprint(scales, lo, sd)
    if form == "history":
        history = (linear[:, :-1].copy(), z[:, :-1].copy())
    else:
        history = None
    for a in RIDGE:
        s = Spec(blend, form, "ridge", a)
        weights = ordinary(linear, truth, a)
        yield (
            s,
            (z @ weights).reshape(-1, 4, 3),
            logrecord(s, transform, fingerprint(weights)),
            history,
        )
    for a in LOGIT:
        start = np.zeros(3 * linear.shape[1])
        for kind in ("logit", "joint", "shuffle"):
            s = Spec(blend, form, kind, a)
            v = optimum(linear, truth, start, kind, 0.0 if kind == "logit" else 2.0, a)
            if kind == "logit":
                start = v.x.copy()
            yield (
                s,
                (z @ v.x.reshape(-1, 3)).reshape(-1, 4, 3),
                logrecord(s, transform, fingerprint(v.x), v),
                history,
            )
    for count in TREES:
        s = Spec(blend, form, "tree", count)
        booster = boosted(linear[:, :-1], truth, count)
        y = booster.predict(z[:, :-1], num_threads=1, raw_score=True)
        sha = hashlib.sha256(booster.model_to_string().encode()).hexdigest()
        yield s, y.reshape(-1, 4, 3), logrecord(s, transform, sha), history


def models(train, truth, query):
    scores, train_words = train
    views, query_words = query
    scale = factor(scores)
    for blend in BLENDS:
        x = observe(scores, train_words, scale, blend)
        q = observe(views, query_words, scale, blend)
        history = None
        for form in FORMS:
            for s, pred, row, prepared in results(
                x, q, train_words, query_words, blend, form, scale, truth
            ):
                if prepared is not None:
                    history = prepared
                    encoding = row["scaling"]
                yield s, pred, row
        check(history is not None)
        for a, pred, sha in kernel_fit(history[0], truth, history[1]):
            s = Spec(blend, "quadratic", "kernel", a)
            yield s, pred.reshape(-1, 4, 3), logrecord(s, encoding, sha)

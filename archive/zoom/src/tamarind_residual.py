"""Conditional retrieval on frozen reader states, with and without a lexical score."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .guten import check
from .tamarind_search import norm, normalize_scores

GROUPS = ("idf", "both")
TARGETS = ("human", "teacher", "blend")
PRIORS = (0.0, 0.6)
EPOCHS = (1, 3, 8)
SEED = 813776
STEP = 0.015
BATCH = 512
SCORES = ("dense", "joint", "z036", "z072", "z108", "z144")
WEIGHTS = (0.36, 0.72, 1.08, 1.44)


@dataclass(frozen=True)
class Fit:
    group: str
    prior: float
    target: str

    @property
    def name(self):
        return f"{self.group}_{'residual' if self.prior else 'direct'}_{self.target}"


CONFIGS = tuple(Fit(*c) for c in product(GROUPS, PRIORS, TARGETS))
HEADS = tuple((g, "identity", 0) for g in GROUPS) + tuple(
    (f.group, f.name, e) for f, e in product(CONFIGS, EPOCHS)
)


def key(group, name, epoch):
    return group + "_identity" if not epoch else f"{name}_e{epoch}"


NAMES = tuple(key(*h) + "_" + s for h in HEADS for s in SCORES)


def vectors(a, means):
    check(a.ndim == 3 and a.shape[0] == len(means))
    return np.concatenate([norm(x - m) for x, m in zip(a, means, strict=True)], axis=1) / np.sqrt(
        len(means)
    )


def whitening(sides, block=1024):
    means = []
    cov = None
    for blocks in sides:
        count = sum(v.shape[1] for v in blocks)
        mean = sum(v.sum(axis=1, dtype="d") for v in blocks) / count
        means.append(mean)
        dim = mean.size
        c = np.zeros((dim, dim))
        for a in blocks:
            for j in range(0, a.shape[1], block):
                x = vectors(a[:, j : j + block], mean)
                c += x.T @ x
        cov = c / count if cov is None else cov + c / count
    check(len(means) == 2)
    cov = (cov + cov.T) / 4
    values, basis = np.linalg.eigh(cov)
    check(values.min() > -1e-10 and abs(values.sum() - 1) < 1e-8)
    ridge = 0.1 * values.mean()
    inverse = (basis / np.sqrt(values + ridge)) @ basis.T
    check(
        np.max(np.abs(inverse @ (cov + ridge * np.eye(len(cov))) @ inverse - np.eye(len(cov))))
        < 1e-8
    )
    return dict(mean=np.stack(means), inverse=inverse)


def features(a, params, side, block=1024):
    check(side in (0, 1))
    mean = params["mean"][side]
    z = np.empty((a.shape[1], mean.size), "f")
    for j in range(0, len(z), block):
        z[j : j + block] = norm(vectors(a[:, j : j + block], mean) @ params["inverse"])
    check(np.allclose(np.linalg.norm(z, axis=1), 1))
    return z


def distribution(a):
    s = a - a.max(axis=1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=1, keepdims=True)
    return s


def supervision(y, bge_query, bge_doc, lex, fit):
    check(len(y) == len(lex) and lex.shape[1] == len(bge_doc) and fit.target in TARGETS)
    if fit.target == "human":
        t = np.zeros_like(lex)
    else:
        t = distribution(40 * (bge_query @ bge_doc.T) + fit.prior * lex)
        if fit.target == "blend":
            t *= 0.5
    k = {"teacher": 0.0, "human": 1.0, "blend": 0.5}[fit.target]
    if k:
        check(y.dtype.kind in "iu" and (y >= 0).all() and (y < len(bge_doc)).all())
        t[np.arange(len(y)), y] += k
    check(np.allclose(t.sum(1), 1, atol=2e-6) and t.dtype == lex.dtype)
    return t


def loss_grad(x, d, w, b, lex, t):
    """Mean loss and exact gradient for one batch competing over the entire collection."""
    n, p = x.shape
    check(w.shape == (p, p) and lex.shape == t.shape == (n, len(d)))
    scores = 20 * ((x @ w) @ d.T) + b * lex
    scores -= scores.max(axis=1, keepdims=True)
    cross = (scores * t).sum(dtype=np.float64)
    np.exp(scores, out=scores)
    denom = scores.sum(axis=1, keepdims=True)
    scores /= denom
    scores -= t
    delta = w.copy()
    delta.flat[:: p + 1] -= 1
    risk = (np.log(denom).sum(dtype=np.float64) - cross) / n + 0.05 * (delta * delta).sum(
        dtype=np.float64
    ) / p
    grad = (20.0 / n) * (x.T @ (scores @ d)) + (0.1 / p) * delta
    check(np.isfinite(grad).all() and np.isfinite(risk) and grad.dtype == w.dtype)
    return risk, grad


def fit_loop(plan, sources, epochs=8):
    rng = np.random.default_rng(SEED)
    p = sources[0].x.shape[1]
    w = np.eye(p, dtype="f")
    m = np.zeros_like(w)
    var = np.zeros_like(w)
    t = 0
    for epoch in range(1, epochs + 1):
        loss = 0.0
        count = 0
        for slot in rng.permutation(len(sources)):
            r = sources[slot]
            order = rng.permutation(len(r.x))
            for i in range(0, len(order), BATCH):
                ids = order[i : i + BATCH]
                lex = r.lex[ids].toarray()
                if plan.prior:
                    lex = normalize_scores(lex)
                target = supervision(r.y[ids], r.tq[ids], r.td, lex, plan)
                cost, g = loss_grad(r.x[ids], r.d, w, plan.prior, lex, target)
                t += 1
                m *= 0.9
                m += 0.1 * g
                var *= 0.999
                var += 0.001 * (g * g)
                w -= STEP * (m / (1 - 0.9**t)) / (np.sqrt(var / (1 - 0.999**t)) + 1e-8)
                loss += len(ids) * cost
                count += len(ids)
        check(np.isfinite(w).all() and count == sum(len(v.y) for v in sources))
        yield (
            epoch,
            w.copy(),
            dict(loss=loss / count, steps=t, questions=count, norm=float(np.linalg.norm(w))),
        )


def logits(q, d, w, lex):
    a = 20 * ((q @ w) @ d.T)
    yield a
    yield a + 0.6 * lex
    z = normalize_scores(a)
    for weight in WEIGHTS:
        yield z + weight * lex

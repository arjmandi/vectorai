"""Matched linear word readers and direct conditional question probabilities."""

from dataclasses import replace

import numpy as np

from .azalea_words import CUT, FOLDS, LAMBDA, OUTPUTS
from .azalea_words import matrix as earlier
from .guten import check
from .magnolia_record import DIRECT, END, WIDTH

METHODS = ("direct", "tangent", "integral")
COLUMNS = (CUT + DIRECT, CUT + END, CUT + WIDTH)
SIZE = COLUMNS[-1]
TERMS = (
    "ll",
    "missing",
    "drop",
    "adv",
    "early",
    "late",
    "sd",
    "worst",
    "best",
    "quant05",
    "quant75",
    "tail",
    "wins",
    "relative",
    "heavy",
    "win_margin",
    "counter",
)


def matrix(old, new):
    a = earlier(old)[:, :CUT]
    x = new.astype("f")
    check(x.shape == (len(a), WIDTH) and (x[:, :96] >= 0).all() and np.isfinite(x).all())
    x[:, :96] = np.log1p(2048 * x[:, :96])
    x[:, DIRECT:] = np.arcsinh(4096 * x[:, DIRECT:])
    return np.column_stack((a, x))


def gram(x, y):
    check(x.shape == (len(y), SIZE) and y.shape == (len(x), OUTPUTS) and np.isfinite(y).all())
    a = np.column_stack((np.ones(len(y)), x, y))
    return a.T @ a


def fit(cov):
    check(cov.shape == (SIZE + OUTPUTS + 1,) * 2 and cov[0, 0] >= 2 and np.isfinite(cov).all())
    mu = cov[0, 1:] / cov[0, 0]
    second = cov[1:, 1:] / cov[0, 0] - np.outer(mu, mu)
    block = second[:SIZE, :SIZE] + np.diag(np.maximum(np.diag(second)[:SIZE], 1e-8) * LAMBDA)
    w = np.zeros((len(METHODS), SIZE + 1, OUTPUTS))
    for k, j in enumerate(COLUMNS):
        w[k, 1 : j + 1] = np.linalg.solve(block[:j, :j], second[:j, SIZE:])
        w[k, 0] = mu[SIZE:] - mu[:j] @ w[k, 1 : j + 1]
    check(np.isfinite(w).all())
    return w


def weights(cases):
    check(len(cases) >= FOLDS)
    return np.stack(
        [fit(sum(c for j, c in enumerate(cases) if j % FOLDS != held)) for held in range(-1, FOLDS)]
    )


def estimate(x, w):
    check(x.shape[1] == SIZE and w.shape == (len(METHODS), SIZE + 1, OUTPUTS))
    return np.stack(
        [x[:, :n] @ weight[1 : n + 1] + weight[0] for n, weight in zip(COLUMNS, w, strict=True)],
        axis=1,
    ).astype("f")


def observation(record):
    pos = record["offset"]
    n = len(pos) - 1
    k = record["keep"].shape[1]
    check(n % k == 0)
    out = []
    for i in range(0, n, k):
        lo, hi = pos[i], pos[i + k]
        check(np.ptp(np.diff(pos[i : i + k + 1])) == 0)
        q = record["full"][lo:hi].reshape(k, -1).astype(float)
        base = record["base"][lo:hi].reshape(k, -1).astype(float)
        check(np.max(np.ptp(base, axis=0)) < 0.0001)
        gain = q - base
        half = max(1, gain.shape[1] // 2)
        rel = q - q.mean(0)
        common = q - q.max(0)
        weighted = (-base) / np.maximum(1.0e-6, (-base).sum(1, keepdims=True))
        values = [
            q.mean(1),
            q.min(1),
            base.mean(1),
            gain.mean(1),
            gain[:, :half].mean(1),
            gain[:, half:].mean(1) if half < gain.shape[1] else gain[:, 0],
            gain.std(1),
            gain.min(1),
            gain.max(1),
            np.quantile(gain, 0.05, axis=1),
            np.quantile(gain, 0.75, axis=1),
            gain[:, -1],
            (common == 0).mean(1),
            rel.std(1),
            (weighted * gain).sum(1),
            common.mean(1),
            (gain < 0).mean(1),
        ]
        out.append(np.column_stack(values))
    x = np.vstack(out)
    check(x.shape == (n, len(TERMS)) and np.isfinite(x).all())
    return x.astype("f")


def augment(likelihood, slot, base):
    visible = slot >= 0
    check(visible.any(1).all() and int(visible.sum()) == len(likelihood))
    columns = []
    names = []
    for k, var in enumerate(TERMS):
        x = likelihood[:, k][slot.clip(min=0)]
        best = np.where(visible, x, -np.inf).max(1, keepdims=True)
        for label, y in (("abs", x), ("gap", x - best)):
            names.append("conditional_" + label + "_" + var)
            columns.append(np.where(visible, y, 0.0))
    return replace(
        base,
        names=base.names + tuple(names),
        x=np.concatenate((base.x, np.stack(columns, axis=-1)), axis=-1),
    )


def proxy(v, k):
    check(k in METHODS and v.shape[1:] == (3, OUTPUTS))
    return np.broadcast_to(v[:, METHODS.index(k) : METHODS.index(k) + 1], v.shape)

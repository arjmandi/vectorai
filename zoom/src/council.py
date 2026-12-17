"""Causal probabilities over the forecast letters. The analytic solution is additive in logits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .crest import ensure
from .velocity_apply import FOUR, QWEN, VOCAB, charges
from .velocity_fit import DEPTHS, PLANS

STEPS = len(DEPTHS)
K = len(PLANS)
TARGETS = ("teacher", "human")
FITS = ("path", "level", "local")
NAMES = (*(k + "_" + s for k in FITS for s in TARGETS), "average", *PLANS)
WIDTH = K * 3 + 4
REG = 0.01


def scale(z):
    ensure(z.ndim == 4 and z.shape[1:] == (STEPS, K, 4) and np.isfinite(z).all())
    r = np.sqrt((z * z).mean(axis=(0, 3)))
    ensure((r > 0).all())
    return r


def features(z, r):
    ensure(
        z.ndim == 4
        and z.shape[1:] == (STEPS, K, 4)
        and r.shape == (STEPS, K)
        and np.isfinite(z).all()
        and (r > 0).all()
    )
    u = z / r[None, :, :, None]
    keys = np.arange(4)
    opinion = keys == u.argmax(3)[..., None]
    largest = np.max(u, axis=3, keepdims=True)
    next_best = np.max(np.where(opinion, -np.inf, u), axis=3, keepdims=True)
    margin = u - np.where(opinion, next_best, largest)
    v = np.concatenate([u, margin, opinion], axis=2).transpose(0, 1, 3, 2)
    a = np.concatenate([v, np.broadcast_to(np.eye(4), v.shape[:-1] + (4,))], axis=3)
    x = a - a.mean(axis=2, keepdims=True)
    return x, opinion.any(2)


def design(x, mode):
    ensure(mode in FITS and x.ndim == 4 and x.shape[1:] == (STEPS, 4, WIDTH))
    if mode == "path":
        v = np.diff(x, axis=1, prepend=x[:, :1])
        return np.concatenate([x, v], axis=3)
    return x


def trajectory(x, w, mode):
    ensure(mode in FITS and x.ndim == 4 and x.shape[2] == 4 and w.shape == (x.shape[1], x.shape[3]))
    flow = np.einsum("ndck,dk->ndc", x, w)
    if mode == "local":
        return flow
    return np.cumsum(flow, axis=1)


def loss(v, data, goal, mode, regularize=REG):
    n, d, _, k = data.shape
    weights = v.reshape(d, k)
    z = trajectory(data, weights, mode)
    lp = z - logsumexp(z, axis=2, keepdims=True)
    value = -(lp * goal[:, None, :]).sum() / (n * d) + regularize * (v @ v) / (2 * d)
    delta = (np.exp(lp) - goal[:, None, :]) / (n * d)
    if mode != "local":
        delta = delta[:, ::-1].cumsum(1)[:, ::-1]
    grad = np.einsum("ndck,ndc->dk", data, delta) + weights * (regularize / d)
    return float(value), grad.ravel()


def fit(x, y, mode):
    data = design(x, mode)
    n, d, _, k = data.shape
    ensure(y.shape == (n,) and y.dtype.kind in "iu" and y.min() >= 0 and y.max() <= 3)
    goal = np.eye(4)[y]
    answer = minimize(
        loss,
        np.zeros(d * k),
        args=(data, goal, mode),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, gtol=1.0e-8, ftol=1.0e-13),
    )
    ensure(np.isfinite(answer.x).all() and np.isfinite(answer.fun))
    return answer.x.reshape(d, k), dict(
        iterations=answer.nit,
        converged=int(answer.success),
        value=answer.fun,
        gradient=np.max(abs(answer.jac)),
        parameters=d * k,
    )


def decide(logit, eligible):
    ensure(
        logit.ndim == 3
        and logit.shape == eligible.shape
        and eligible.dtype == bool
        and eligible.any(2).all()
        and np.isfinite(logit).all()
    )
    k = np.argmax(np.where(eligible, logit, -np.inf), axis=2)
    chosen = k[..., None] == np.arange(4)
    high = np.take_along_axis(logit, k[..., None], axis=2)[..., 0]
    return k, high - logsumexp(np.where(chosen, -np.inf, logit), axis=2)


@dataclass(frozen=True)
class Proposal:
    name: str
    answer: np.ndarray
    confidence: np.ndarray
    head: np.ndarray
    fixed: np.ndarray
    running: bool

    def __post_init__(self):
        ensure(
            self.name in NAMES
            and self.answer.ndim == 2
            and self.confidence.shape == self.answer.shape
            and self.answer.shape[1] == STEPS
        )
        ensure(
            self.head.shape == self.fixed.shape == (STEPS,)
            and self.head.dtype.kind == "i"
            and self.fixed.dtype.kind == "i"
            and self.head.min() > 0
            and self.fixed.min() > 0
            and np.isfinite(self.confidence).all()
        )

    def work(self, start):
        ensure(0 <= start < STEPS)
        # Cost of forecasts through every possible stop. The horizon of tile
        # projections is already included for the original score-history method.
        bill = self.head.copy()
        if start and not self.running:
            tile = (
                FOUR * DEPTHS[start - 1] if self.name not in PLANS or self.name == "history" else 0
            )
            bill[start:] -= self.head[start - 1] - tile
        ensure((bill[start:] >= self.fixed[start:]).all())
        return bill


def committee_cost(gates, mode):
    ensure(mode in (*FITS, "average"))
    # Collect the shared small tile once per layer, including the complete history.
    reads = np.array(
        [
            sum(v[j].model.elements - 4 for v in gates.values() if v[j].model is not None)
            for j in range(STEPS)
        ],
        dtype=np.int64,
    )
    size = K if mode == "average" else WIDTH * (2 if mode == "path" else 1)
    reads += 4 * size
    tile = np.array(DEPTHS, dtype=np.int64) * FOUR
    running = mode in ("path", "level")
    return tile + reads.cumsum(), tile + (reads.cumsum() if running else reads), running


def proposals(z, params, gates):
    x, mask = features(z, params["scale"])
    for mode in FITS:
        d = design(x, mode)
        costs = committee_cost(gates, mode)
        for target in TARGETS:
            name = mode + "_" + target
            v = trajectory(d, params[name], mode)
            yield Proposal(name, *decide(v, mask), *costs)
    mean = (z / params["scale"][None, :, :, None]).mean(2)
    yield Proposal("average", *decide(mean, mask), *committee_cost(gates, "average"))
    for j, m in enumerate(PLANS):
        h = z[:, :, j, :]
        p = np.argmax(h, axis=2)
        ordered = np.sort(h, axis=2)
        score = (ordered[:, :, 3] - ordered[:, :, 2]) / np.array([g.scale for g in gates[m]])
        yield Proposal(m, p, score, charges(gates[m], True), charges(gates[m], False), False)


def native(panel):
    return panel["unit"] * QWEN.layers + VOCAB

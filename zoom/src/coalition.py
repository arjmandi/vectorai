"""A normalized distribution over hidden explanations. No addresses from the answer at inference."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

from .native import extension


def coefficients(table, positive=True):
    a = np.asarray(table, dtype="d")
    if (
        a.ndim != 3
        or not a.size
        or a.shape[1:] != (5, 5)
        or not np.isfinite(a).all()
        or a.min() < 0
    ):
        raise ValueError("Check count dimensions")
    if positive and (
        a[:, 0].any()
        or np.triu(a, 1).any()
        or not np.allclose(a.sum((1, 2)), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError(
            "Count mass must sum to one per row with 1 <= total <= 4 and 0 <= present <= total"
        )
    return a


def relative(raw):
    a = np.asarray(raw, "d")
    if a.ndim != 2 or len(a) == 0 or a.shape[1] < 4 or not np.isfinite(a).all():
        raise ValueError("Check logits")
    return np.maximum(a - a.max(axis=1, keepdims=True), -28.0)


def descriptors(logits, flag, prior, df):
    """Features for each component. The first is a null topic with fixed logit zero."""
    x = relative(logits)
    n, p = x.shape
    m = np.asarray(flag)
    b, d = (np.asarray(a, dtype="d") for a in (prior, df))
    if (
        m.ndim != 3
        or not (m.shape[:2] == b.shape == d.shape)
        or (n, p) != (m.shape[0], m.shape[2])
        or m.dtype != bool
        or not m.size
    ):
        raise ValueError("Check topic memberships")
    if not np.isfinite(d).all() or d.min() <= 0 or not np.isfinite(b).all():
        raise ValueError("Nonfinite topic signals")
    count = m.sum(axis=2)
    order = (-x).argsort(axis=1, kind="stable")
    top = np.take_along_axis(m, order[:, None, : min(16, p)], axis=2)
    u = softmax(x, axis=1)
    mass = np.einsum("nap,np->na", m, u)
    logmass = np.log(0.02 + mass)
    item = np.broadcast_to(np.arange(1, m.shape[1] + 1), b.shape)
    base = np.stack(
        [
            np.ones_like(b),
            b.clip(-8, 8) / 3,
            (b - b.max(axis=1, keepdims=True)).clip(-8, 0) / 3,
            np.log(d / 100) / 3,
            np.log((count + 1) / 48) / 3,
            np.log(item) / 2,
            top[:, :, 0],
            top[:, :, :4].mean(2),
            top.mean(2),
            mass,
            logmass / 2,
        ],
        axis=2,
    )
    # Known conditioning variable in the probability law, averaged out at inference.
    by_count = np.array([0, -1.0, -0.25, 0.25, 0.75])[None, :, None, None]
    signals = np.concatenate(
        [np.broadcast_to(base[:, None], (n, 5, *base.shape[1:])), base[:, None] * by_count], axis=-1
    )
    signals = np.pad(signals, ((0, 0), (0, 0), (1, 0), (0, 0)))
    present = np.pad(m, ((0, 0), (1, 0), (0, 0)), constant_values=True)
    return x, np.ascontiguousarray(present), signals


def validate(x, m, hits, signals, total):
    if x.ndim != 2 or not x.size or m.ndim != 3 or not m.size:
        raise ValueError("Check passage shapes")
    n, p = x.shape
    if not 4 <= p <= 65536 or x.min() < -28 or x.max() > 0 or not np.isfinite(x).all():
        raise ValueError("Invalid scaled input")
    if m.shape[0] != n or m.shape[2] != p or m.dtype != bool or not m[:, 0].all():
        raise ValueError("Missing null component")
    if (
        hits.shape != x.shape
        or hits.dtype != bool
        or total.shape != (n,)
        or total.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid targets")
    if np.any((total < 1) | (total > 4) | (hits.sum(1) > total)):
        raise ValueError("Inconsistent source counts")
    if (
        signals.ndim != 4
        or signals.shape[:3] != (n, 5, m.shape[1])
        or not np.isfinite(signals).all()
    ):
        raise ValueError("Invalid topic conditionals")


def observed(theta, x, m, hits, features):
    """Return log likelihood terms and posterior responsibilities for observed subsets."""
    tau, beta = theta[:2]
    base = extension("coalition").kernel(x, m, hits, tau, beta)
    prior = log_softmax(features @ theta[2:], axis=1)
    joint = base[:, :, 0] + prior
    logp = logsumexp(joint, axis=1)
    post = np.exp(joint - logp[:, None])
    return logp, post, prior, base


def loss(theta, x, m, hits, features, reg):
    logp, post, prior, base = observed(theta, x, m, hits, features)
    arg = theta.copy()
    arg[0] -= 1
    risk = -logp.sum() + 0.5 * reg * np.dot(arg, arg)
    grad = np.concatenate(
        [
            np.einsum("na,nad->d", -post, base[:, :, 1:]),
            np.einsum("na,nad->d", np.exp(prior) - post, features),
        ]
    )
    return risk, grad + reg * arg


def fit(x, m, signals, hits, total, null=False, reg=2.0):
    validate(x, m, hits, signals, total)
    feat = signals[np.arange(len(x)), total]
    if null:
        m = m[:, :1]
        feat = feat[:, :1]
    theta = np.zeros(feat.shape[2] + 2)
    theta[0] = 1.0
    theta[1] = 0.0 if null else 1.5
    if not null:
        theta[3] = 3.0
    result = minimize(
        loss,
        theta,
        args=(x, m, hits, feat, reg),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.15, 2.4), (0.0, 8.0), *((-10.0, 10.0),) * feat.shape[2]],
        options={"maxiter": 160, "ftol": 1e-10},
    )
    if not np.isfinite(result.fun) or not result.success:
        raise ArithmeticError(str(result.message))
    logp, post, prior, _ = observed(result.x, x, m, hits, feat)
    stats = dict(
        tau=float(result.x[0]),
        penalty=float(result.x[1]),
        nll=float(-logp.mean()),
        prior=float(np.exp(prior[:, 0]).mean()),
        posterior=float(post[:, 0].mean()),
        iterations=result.nit,
        evaluations=result.nfev,
    )
    return result.x, stats


def weights(theta, x, flags, signals, null=False):
    if null:
        flags = flags[:, :1]
        signals = signals[:, :, :1]
    if (
        signals.ndim != 4
        or flags.ndim != 3
        or not x.size
        or x.ndim != 2
        or x.shape[1] < 4
        or flags.dtype != bool
        or signals.shape[:3] != (len(x), 5, flags.shape[1])
        or (flags.shape[0], flags.shape[2]) != x.shape
        or theta.shape != (signals.shape[-1] + 2,)
        or not np.isfinite(theta).all()
        or not np.isfinite(signals).all()
        or not np.isfinite(x).all()
        or x.max() > 0
        or x.min() < -28
        or not 0.15 <= theta[0] <= 2.4
        or not 0 <= theta[1] <= 8.0
    ):
        raise ValueError("Invalid parameters")
    prior = softmax(signals @ theta[2:], axis=2)
    u = np.exp(theta[0] * x[:, None, :] - theta[1] * (~flags))
    return u, prior


@dataclass
class Distribution:
    w: np.ndarray
    topic: np.ndarray
    counts: np.ndarray
    share: np.ndarray
    hit: np.ndarray
    complete: np.ndarray

    @classmethod
    def from_components(cls, w, counts, topic):
        w = np.asarray(w, "d")
        topic = np.asarray(topic, "d")
        counts = coefficients(counts)
        if (
            w.ndim != 3
            or not w.size
            or w.shape[0] != len(counts)
            or w.shape[2] < 4
            or w.min() < 1e-34
            or w.max() > 1e8
            or not np.isfinite(w).all()
        ):
            raise ValueError("Invalid relative weights")
        if (
            topic.shape != (len(w), 5, w.shape[1])
            or not np.isfinite(topic).all()
            or topic.min() < 0
            or not np.allclose(topic.sum(axis=2), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Invalid topic mass")
        s, h, c = extension("coalition").law(w, counts, topic)
        sizes = np.arange(5)
        check = counts * sizes[None, None, :]
        if not (
            np.isfinite(c).all()
            and np.allclose(
                s.sum(1),
                (check / np.maximum(1, sizes[None, :, None])).sum((1, 2)),
                rtol=0,
                atol=1e-9,
            )
            and np.allclose(h.sum(1), check.sum((1, 2)), rtol=0, atol=1e-9)
        ):
            raise ArithmeticError("Marginal total inconsistent with missing mass")
        return cls(w, topic, counts, s, h, c)

    def gain(self, index, order, cuts=(1, 3, 5, 8), alpha=0.5):
        seq = np.asarray(order)
        if (
            not len(cuts)
            or min(cuts) < 1
            or any(a >= b for a, b in zip(cuts, cuts[1:], strict=False))
            or not 0 <= index < len(self.w)
            or seq.ndim != 1
            or len(seq) < max(cuts)
            or seq.dtype.kind not in "iu"
            or len(set(seq)) != len(seq)
            or seq.min() < 0
            or seq.max() >= self.w.shape[-1]
        ):
            raise ValueError("Bad display")
        z = np.zeros((self.w.shape[1], 5))
        z[:, 0] = 1.0
        for pos in seq[: cuts[-1]]:
            z[:, 1:] += self.w[index, :, pos, None] * z[:, :-1]
        complete = float((z[:, 1:] * self.complete[index]).sum())
        frac = float(np.mean(np.cumsum(self.share[index, seq])[np.array(cuts) - 1]))
        return complete + alpha * frac, complete, frac

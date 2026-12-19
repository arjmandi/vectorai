"""A local observation model. Nothing from another paid location enters an updated probability."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

from .marker_buy import Channel

EDGES = np.array([-10.5, -9, -7, -5, -3, -1, 1, 3, 5], float)
PRIORS = ("plain", "corrected")
POST = ("continuous", "binned")


def margin(p):
    return logit(np.clip(p.astype(float), 1.0e-9, 1 - 1.0e-9))


def signal(p):
    return np.searchsorted(EDGES, margin(p))


def likelihood(x, coef):
    return softmax(x @ coef, axis=1)


@dataclass
class Profile:
    features: np.ndarray
    small: np.ndarray
    first: np.ndarray

    def take(self, indices):
        return Profile(self.features[indices], self.small[indices], self.first[indices])


def features(book, prepared):
    left = prepared["lower"]
    right = prepared["upper"]
    prob = prepared["one_new"]
    m, k = prob.shape
    if left.shape != prob.shape or left.shape != right.shape or m != book.ptr[-1]:
        raise ValueError("Check work ownership")
    length = np.diff(book.ptr)
    loc = np.repeat(np.arange(len(book)), length)
    width = length[loc]
    place = (np.arange(m) - book.ptr[loc] + 0.5) / width

    def repeat(x):
        return np.broadcast_to(np.asarray(x)[:, None], prob.shape)

    shared, lex, first, direct = [prepared[n] for n in ("shared", "lexical", "first", "one_direct")]
    z = margin(prob)
    a = margin(shared)
    b = margin(lex)
    max_statement = np.maximum.reduceat(prob, book.ptr[:-1], axis=0)[loc]
    strength = prob.sum(1)
    amount = np.add.reduceat(prob, book.ptr[:-1], axis=0)[loc]
    prior = np.roll(prob, 1, axis=0).copy()
    prior[book.ptr[:-1]] = 0.0
    next_ = np.roll(prob, -1, axis=0).copy()
    next_[book.ptr[1:] - 1] = 0.0
    common = np.stack(
        [
            np.ones_like(prob),
            ((z + 4) / 4).clip(-2, 3),
            prob,
            ((a + 4) / 4).clip(-2, 3),
            ((b + 4) / 4).clip(-2, 3),
            shared - lex,
            np.abs(shared - lex),
            right - left - 1,
            repeat(place),
            repeat(book.cues),
            repeat(np.log(book.words + 1.0) / 3 - 1),
            repeat(np.log(width) / 2 - 2),
            prior,
            next_,
            max_statement,
            repeat(np.minimum(strength, 3)),
        ],
        -1,
    )
    larger = np.stack(
        [
            np.clip(z - margin(direct), -3, 3),
            np.clip(z - margin(first), -3, 3),
            direct - first,
            np.clip(amount, 0, 3) - prob,
            prob * (right - left - 1),
            np.square(prob - 0.5),
            prob * max_statement,
            repeat(prob.max(1)),
            repeat((place - 0.5) ** 2),
            np.abs(prior - next_),
            np.maximum(prior, next_),
            np.minimum(prior, next_),
            prob * (shared - lex),
        ],
        -1,
    )
    topic = np.broadcast_to(np.eye(k)[None, :, :], (m, k, k))
    x = np.concatenate([common, larger, topic], axis=-1).reshape(m * k, -1)
    return Profile(x, common.reshape(m * k, -1), prob.reshape(-1))


def with_signal(profile, p):
    z = (margin(p) / 4).clip(-3, 2)
    raw = np.column_stack(
        [
            p,
            z,
            z * z,
            np.maximum(z, 0),
            p * profile.first,
            p * profile.small[:, 7],
            z * profile.small[:, 1],
            z * profile.small[:, 4],
            np.abs(profile.first - p),
            np.minimum(profile.first, p),
            np.maximum(profile.first, p),
        ]
    )
    return np.column_stack([profile.features, raw])


def logistic(x, offset, y, ridge):
    data = np.asarray(y, float)
    penalty = np.full(x.shape[1], ridge)
    penalty[0] = 0.01

    def loss(beta):
        z = x @ beta + offset
        risk = np.sum(np.logaddexp(0.0, z) - data * z) + 0.5 * penalty @ (beta * beta)
        grad = x.T @ (expit(z) - data) + penalty * beta
        return float(risk), grad

    return minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=240, ftol=1.0e-11),
    )


def categorical(x, labels):
    width = len(EDGES) + 1
    n = len(x)
    prior = np.log((np.bincount(labels, minlength=width) + 0.5) / (n + width / 2))
    loc = np.arange(n)
    ridge = np.full((x.shape[1], width), 22.0)
    ridge[0] = 0.2
    adj = prior - prior.mean()
    start = np.zeros_like(ridge)
    start[0] = adj

    def loss(beta):
        coef = beta.reshape(start.shape)
        a = x @ coef
        a -= a.max(1, keepdims=True)
        z = -a[loc, labels].sum()
        np.exp(a, out=a)
        total = a.sum(1, keepdims=True)
        z += np.log(total).sum()
        a /= total
        a[loc, labels] -= 1
        delta = coef - start
        term = delta * ridge
        return float(z + 0.5 * np.sum(delta * term)), (x.T @ a + term).ravel()

    # Whiten the initial curvature. Same objective and initial parameters.
    p = softmax(prior)
    fisher = np.diag(p) - np.outer(p, p)
    hessian = np.kron(x.T @ x, fisher) + np.diag(ridge.ravel())
    scale = np.linalg.inv(np.linalg.cholesky(hessian)).T

    def conditioned(beta):
        value, grad = loss(start.ravel() + scale @ beta)
        return value, scale.T @ grad

    result = minimize(
        conditioned,
        np.zeros(start.size),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1200, ftol=1.0e-13, maxcor=24),
    )
    result.x = start + (scale @ result.x).reshape(start.shape)
    _, result.jac = loss(result.x.ravel())
    return result


def estimate(profile, y, b):
    if not (
        y.dtype == bool
        and np.isfinite(b).all()
        and np.all((b >= 0) & (b <= 1))
        and y.any()
        and (~y).any()
    ):
        raise ValueError("Check fitting data")
    z = margin(profile.first)
    response = signal(b)
    fits = {
        "prior": logistic(profile.features, z, y, 36.0),
        "direct": logistic(with_signal(profile, b), z, y, 18.0),
        "yes": categorical(profile.small[y], response[y]),
        "no": categorical(profile.small[~y], response[~y]),
    }
    work = []
    out = {}
    for key, f in fits.items():
        grad = float(abs(f.jac).max())
        if not (f.success or grad < 0.01) or not np.isfinite(f.x).all():
            raise ArithmeticError(f"Unfinished fit {key}, {grad} {f.message}")
        work.append(
            dict(
                model=key,
                loss=f.fun,
                grad=grad,
                iterations=f.nit,
                calls=f.nfev,
                parameters=f.x.size,
            )
        )
        out[key] = f.x
    return out, work


def channel(p, up, down):
    return Channel(up * p[:, None], down * (1 - p[:, None]))


def update(prior, true, false):
    mass = true * prior + false * (1 - prior)
    return np.divide(true * prior, mass, out=prior.copy(), where=mass > 0)


def forecast(profile, model):
    return dict(
        corrected=expit(margin(profile.first) + profile.features @ model["prior"]),
        plain=profile.first,
        yes=likelihood(profile.small, model["yes"]),
        no=likelihood(profile.small, model["no"]),
    )


def revise(profile, model, paid):
    """Call only on available assignments. This is the entire interface to the paid marker score."""
    if (
        len(profile.first) != len(paid)
        or not np.isfinite(paid).all()
        or np.any((paid < 0) | (paid > 1))
    ):
        raise ValueError("An unobserved marker reached the readout")
    return expit(margin(profile.first) + with_signal(profile, paid) @ model["direct"])


def binned(prior, yes, no, paid):
    if not np.isfinite(paid).all() or np.any((paid < 0) | (paid > 1)):
        raise ValueError("A score outside the purchased view reached the readout")
    j = signal(paid)
    i = np.arange(len(j))
    return update(prior, yes[i, j], no[i, j])

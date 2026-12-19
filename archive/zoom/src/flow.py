"""One-sided, query-conditioned evidence flow and its lazy exact solver."""

import numpy as np

from .read import NULL, SCORE


def penalty(observations, scale=1.0, center=1.0, null=1.0):
    """The verifier supplies an unconstrained margin. The log likelihood cannot be positive."""
    margin = (observations[..., SCORE].astype(np.float64) - null * observations[..., NULL]) - center
    return -np.logaddexp(0.0, -scale * margin)


def advance(log_mass, log_likelihood, t=1.0):
    x = log_mass + t * log_likelihood
    x = x - x.max(axis=-1, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=-1, keepdims=True)


def rhs(p, ll):
    return p * (ll - (p * ll).sum(axis=-1, keepdims=True))


def replay(prior, ll, t=1.0):
    """All candidates are pre-evaluated for replay. Stop by looking at the prefix alone."""
    if not (
        np.isfinite(prior).all()
        and np.isfinite(ll).all()
        and np.all(ll <= 0)
        and np.all(np.diff(prior, axis=1) <= 0)
        and t >= 0
    ):
        raise ValueError(
            "The certificate requires sorted finite priors and nonpositive corrections"
        )
    scores = prior + t * ll
    best = np.maximum.accumulate(scores, axis=1)
    n = 1 + (best[:, :-1] < prior[:, 1:]).sum(axis=1)
    winner = scores.argmax(axis=1)
    assert np.all(winner < n)
    return winner, n


def lazy(prior, observe, t=1.0, k=1):
    """Exact top k with stable ties. observe(i) returns one nonpositive correction and payload."""
    p = np.asarray(prior)
    if (
        p.ndim != 1
        or not 1 <= k <= len(p)
        or t < 0
        or not np.isfinite(p).all()
        or np.any(np.diff(p) > 0)
    ):
        raise ValueError("Invalid input")
    best = []
    count = 0
    for i, b in enumerate(p):
        if len(best) == k and b <= best[-1][0]:
            break
        x, payload = observe(i)
        if not np.isfinite(x) or x > 0:
            raise ValueError("Correction exceeds upper bound")
        count += 1
        best.append((float(b + t * x), i, payload))
        best.sort(key=lambda r: (-r[0], r[1]))
        best = best[:k]
    return best, count

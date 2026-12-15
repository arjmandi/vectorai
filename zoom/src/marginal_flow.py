"""A single posterior from overlapping, noisy evidence head predictions.

Over a finite hypothesis space and a nonnegative binary incidence matrix A,
minimize KL(p || q) + alpha / 2 * ||Ap-b||^2. The ODE follows the negative
simplex gradient in the Fisher metric. Its low-dimensional dual has an
unconstrained objective and a computable primal-dual gap.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from .coverage import OFFSETS


@dataclass
class State:
    probability: np.ndarray
    means: np.ndarray
    residual: np.ndarray
    dual: np.ndarray
    gap: float


class Problem:
    def __init__(self, a, b, q, alpha):
        self.a = csr_matrix(a, dtype="d")
        self.at = self.a.T.tocsr()
        self.target = np.asarray(b, "d")
        prior = np.asarray(q, "d")
        self.alpha = float(alpha)
        if (
            min(self.a.shape) < 1
            or self.a.shape != (self.target.size, prior.size)
            or self.target.ndim != 1
            or prior.ndim != 1
            or (prior <= 0).any()
            or not np.isfinite(prior).all()
            or not np.isfinite(prior.sum())
            or not np.isfinite(self.target).all()
            or (self.a.data != 1).any()
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError("Check prior support, incidence and observation dimensions")
        self.logq = np.log(prior / prior.sum())
        self.length = float(max(1, np.diff(self.at.indptr).max()))
        self.lipschitz = 1.0 + self.alpha * self.length

    def trace(self, z):
        y = self.logq - self.at @ z
        e = np.exp(y - y.max())
        p = e / e.sum()
        mu = self.a @ p
        r = self.alpha * (mu - self.target) - z
        return State(p, mu, r, z, float(r @ r) / (2.0 * self.alpha))

    def direct(self, tol=1.0e-10):
        def objective(z):
            u = self.logq - self.at @ z
            lse = logsumexp(u)
            p = np.exp(u - lse)
            return lse + z @ self.target + 0.5 * (
                z @ z
            ) / self.alpha, self.target + z / self.alpha - self.a @ p

        r = minimize(
            objective,
            np.zeros_like(self.target),
            jac=True,
            method="L-BFGS-B",
            options=dict(gtol=tol, ftol=1.0e-15, maxiter=300),
        )
        state = self.trace(r.x)
        if state.gap > 1.0e-10:
            raise ArithmeticError(f"Unresolved optimum with gap {state.gap}")
        return state, r.nfev

    def path(self, steps=128, method="flow"):
        if method not in ("flow", "accelerated", "local") or steps < 0:
            raise ValueError("Invalid scheme")
        z = np.zeros_like(self.target)
        old = z
        momentum = (np.sqrt(self.lipschitz) - 1.0) / (np.sqrt(self.lipschitz) + 1.0)
        for t in range(steps + 1):
            state = self.trace(z)
            yield state
            if t == steps:
                break
            if method == "local":
                # Non-certified trial step. No convergence assumption is needed
                # for the independent a posteriori bound.
                z = z + state.residual / (1.0 + self.alpha * 0.75)
            else:
                update = z + state.residual / self.lipschitz
                if method == "accelerated":
                    z = update + momentum * (update - old)
                    old = update
                else:
                    z = update

    def certificate(self, state, inspect):
        """Certify the highest marginal among the requested incidence rows."""
        ids = np.asarray(inspect)
        if ids.ndim != 1 or len(ids) < 1 or (ids < 0).any() or (ids >= len(state.means)).any():
            raise ValueError("No valid alternatives")
        a = state.means[ids]
        d = self.target[ids] + state.dual[ids] / self.alpha
        if len(a) == 1:
            return ids[0], np.inf

        def advantage(v, bound):
            pick = v.argmax()
            top = np.partition(v, -2)
            return ids[pick], float(top[-1] - top[-2] - bound)

        u = advantage(a, np.sqrt(2.0 * state.gap))
        v = advantage(d, 2.0 * np.sqrt(state.gap / self.alpha))
        return u if u[1] > v[1] else v


def operator(ids, n):
    """Build 5- and 3-sentence cover and 1-sentence membership measurements."""
    loc = np.asarray(ids, dtype=int)
    if loc.ndim != 1 or n < 5 or (loc < 0).any() or (loc >= n).any() or not len(loc):
        raise ValueError("Invalid addresses")
    left = np.minimum(n - 5, np.maximum(loc - 2, 0))
    start = (left[:, None] + OFFSETS[None, :, 0]).ravel()
    stop = start + np.tile(OFFSETS[:, 1], len(loc))
    incidence = []
    for h in (5, 3):
        at = np.minimum(n - h, np.maximum(loc - h // 2, 0))[:, None]
        incidence.append((at <= start) & (stop <= at + h))
    incidence.append((start <= loc[:, None]) & (loc[:, None] < stop))
    matrix = np.column_stack([np.concatenate(incidence), np.zeros(3 * len(ids), bool)])
    # Identical legal displays are one action in the certificate.
    _, first = np.unique(left, return_index=True)
    return csr_matrix(matrix), np.sort(first)

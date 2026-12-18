"""Exact conditional loss for groups of up to four versions of a question."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.optimize import minimize

from .guten import check


@lru_cache(maxsize=121)
def assignments(y):
    check(1 <= len(y) <= 4 and all(k in range(3) for k in y))
    return np.array(sorted(set(permutations(y))), "i")


@dataclass(frozen=True)
class Contrast:
    y: np.ndarray
    group: np.ndarray
    gold: np.ndarray
    member: np.ndarray
    choice: np.ndarray
    starts: np.ndarray
    index: np.ndarray
    offset: np.ndarray
    compound: np.ndarray
    wrong: np.ndarray

    @classmethod
    def make(cls, y, g):
        t = np.asarray(y, dtype="i")
        check(t.ndim == 1 and len(g) == len(t) and t.min() >= 0 and t.max() < 3)
        _, u, count = np.unique(g, return_counts=True, return_inverse=True)
        check(count.min() >= 1 and count.max() <= 4)
        own = np.argsort(u, kind="stable")
        edges = np.r_[0, count.cumsum()]
        gold = np.arange(len(t)) * 3 + t
        cols = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            rows = own[a:b]
            v = assignments(tuple(t[rows].tolist()))
            # Every row of v preserves all three class counts.
            cols.append(3 * rows + v)
        frequency = np.array([len(q) for q in cols])
        member = np.repeat(np.arange(len(cols)), frequency)
        choice = np.repeat(np.arange(len(member)), count[member])
        starts = np.r_[0, count[member].cumsum()[:-1]]
        index = np.concatenate([q.ravel() for q in cols])
        offset = np.r_[0, frequency.cumsum()[:-1]]
        compound = np.repeat(u, 2)
        wrong = np.arange(len(t) * 3).reshape(-1, 3)[np.arange(3) != t[:, None]]
        check(len(choice) == len(index) and len(member) == len(starts))
        return cls(t, u, gold, member, choice, starts, index, offset, compound, wrong)

    def permutations(self, z):
        """Unreduced losses and gradient of their sum, with no sampling."""
        flat = z.ravel()
        by_label = flat - flat[self.gold].repeat(3)
        d = np.add.reduceat(by_label[self.index], self.starts)
        top = np.maximum.reduceat(d, self.offset)
        prob = np.exp(d - top[self.member])
        sums = np.add.reduceat(prob, self.offset)
        prob /= sums[self.member]
        grad = np.bincount(self.index, weights=prob[self.choice], minlength=z.size)
        grad[self.gold] -= 1
        return top + np.log(sums), grad.reshape(z.shape)

    def one_error(self, z):
        """Log odds for the union of single-row alternatives to the entire group."""
        d = z.ravel()[self.wrong] - z.ravel()[self.gold].repeat(2)
        peak = np.zeros(len(self.offset))
        np.maximum.at(peak, self.compound, d)
        mass = np.exp(d - peak[self.compound])
        total = np.exp(-peak) + np.bincount(self.compound, weights=mass)
        prob = (mass / total[self.compound]).reshape(len(z), 2)
        grad = np.empty(z.size)
        grad[self.wrong] = prob.ravel()
        grad[self.gold] = -prob.sum(1)
        return peak + np.log(total), grad.reshape(z.shape)

    def ordinary(self, z):
        peak = z.max(1)
        mass = np.exp(z - peak[:, None])
        total = mass.sum(1)
        grad = np.ascontiguousarray(mass / total[:, None])
        grad.ravel()[self.gold] -= 1
        return peak + np.log(total) - z.ravel()[self.gold], grad

    def loss(self, z, kind, weight=0.0):
        if kind == "conditional":
            a, da = self.permutations(z)
        elif kind == "single":
            a, da = self.one_error(z)
        else:
            check(kind == "row")
            a, da = self.ordinary(z)
        value = a.sum()
        if weight:
            check(kind == "row" and weight > 0)
            b, db = self.permutations(z)
            value += weight * b.sum()
            da += weight * db
        return value / len(z), da / len(z)


def objective(theta, x, offset, contrast, kind, weight, rho, intercept):
    parameter = theta.reshape(-1, 3)
    v, g = contrast.loss(x @ parameter + offset, kind, weight)
    b = x.T @ g
    pay = slice(None, -1 if intercept else None)
    b[pay] += rho * parameter[pay]
    return v + rho * 0.5 * np.square(parameter[pay]).sum(), b.ravel()


def fit(x, offset, contrast, kind, weight, rho, intercept):
    x = np.ascontiguousarray(x, dtype="d")
    check(x.ndim == 2 and len(x) == len(contrast.y) and np.isfinite(x).all())
    check(not intercept or (x[:, -1] == 1).all())
    check(kind != "conditional" or not intercept)
    args = (x, offset, contrast, kind, weight, rho, intercept)
    initial = np.zeros(3 * x.shape[1])
    q = minimize(
        objective,
        initial,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "maxls": 45},
    )
    check(np.isfinite(q.x).all() and np.isfinite(q.fun) and np.isfinite(q.jac).all())
    check(q.fun <= objective(initial, *args)[0] + 1e-10)
    report = dict(
        loss=float(q.fun), steps=int(q.nit), status=int(q.status), residual=float(abs(q.jac).max())
    )
    return q.x.reshape(-1, 3), report

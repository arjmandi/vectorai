"""Accounting on a fixed sequence of potential reader trajectories, separate from selection."""

from dataclasses import dataclass

import numpy as np

from .sentry_coin import Counter


def offers(score, cuts):
    """First qualifying depth in each stage. The last column is always the full reader."""
    score = np.asarray(score, float)
    if (
        score.ndim != 2
        or len(score) != len(cuts)
        or min(score.shape) < 1
        or not np.isfinite(score).all()
        or cuts.ndim != 2
        or not cuts.shape[1]
    ):
        raise ValueError("Check opportunity and plan dimensions")
    n, d = score.shape
    out = np.full((n, cuts.shape[1] + 1), d, np.int32)
    for k in reversed(range(d)):
        i, j = np.where(score[:, k, None] >= cuts)
        out[i, j] = k
    return out


@dataclass(frozen=True)
class Flow:
    proposed: np.ndarray
    stage: np.ndarray
    audited: np.ndarray
    caught: np.ndarray
    released: np.ndarray
    end: np.ndarray
    failure: float

    @property
    def uses(self):
        return self.released.sum(1)


def tail(bad, probs, limit):
    """Compute overflow by summation, without subtracting from one."""
    n, k = bad.shape
    if not (
        probs.shape == (k,)
        and 0 <= limit < n
        and bad.dtype == bool
        and np.isfinite(probs).all()
        and probs.min() > 0
        and probs.max() <= 1
    ):
        raise ValueError("Check probability table or error allowance")
    m = np.zeros((k + 1, limit + 1))
    m[0, 0] = 1.0
    loss = 0.0
    for i in np.flatnonzero(bad.any(1)):
        chosen = np.flatnonzero(bad[i])
        moved = m[chosen]
        m[chosen] = 0.0
        non = 1.0 - probs[chosen]
        loss += moved[:, -1] @ non
        m[chosen, 1:] += moved[:, :-1] * non[:, None]
        m[chosen + 1] += moved * probs[chosen, None]
    if abs(loss + m.sum() - 1) > 2e-10:
        raise ArithmeticError("Lost probability")
    return float(loss)


def expected(score, bad, plan):
    picked = offers(score, plan.cuts)
    n, k = plan.cuts.shape
    d = score.shape[1]
    if bad.shape != score.shape or bad.dtype != bool:
        raise ValueError("Invalid error matrix")
    error = np.column_stack([bad, np.zeros(n, bool)])[np.arange(n)[:, None], picked[:, :-1]]
    p = np.asarray(plan.law.probs)
    states = np.zeros((n + 1, k + 1))
    states[0, 0] = 1.0
    rates = error * p
    for i in range(n):
        flow = states[i, :-1] * rates[i]
        states[i + 1] = states[i]
        states[i + 1, :-1] -= flow
        states[i + 1, 1:] += flow
    funds = states[:-1, :-1]
    audits = funds * p * (picked[:, :-1] < d)
    caught = funds * rates
    release = funds * (1 - p) * (picked[:, :-1] < d)
    broken = tail(error, p, plan.law.allow)
    out = np.zeros((n, d + 1))
    for j in range(k):
        out[np.arange(n), picked[:, j]] += release[:, j]
    out[:, d] = states[:-1, -1] + (funds - release).sum(1)
    if (
        not np.allclose(out.sum(1), 1.0, rtol=0, atol=2e-10)
        or not np.allclose(states.sum(1), 1.0, rtol=0, atol=2e-10)
        or states.min() < -1e-14
        or out.min() < -1e-14
        or broken > float(plan.law.failure) + 2e-10
        or abs(caught.sum() - states[-1] @ np.arange(k + 1)) > 2e-10
        or (out[:, :-1] * bad).sum() > float(plan.law.expected_limit) + 2e-9
    ):
        raise ArithmeticError("Flow verification failed")
    return Flow(picked, states[:-1], audits, caught, out, states[-1], broken)


@dataclass(frozen=True)
class Actual:
    stage: np.ndarray
    offered: np.ndarray
    completed: np.ndarray
    audits: int
    catches: int
    saved: int


def replay(score, choices, plan, seed):
    """Only depend on the paid scores for the current stage, and on earlier checked offers."""
    n, k = plan.cuts.shape
    d = score.shape[1]
    if score.shape[0] != n or choices.shape != (n, d + 1) or not np.isfinite(score).all():
        raise ValueError("Bad trajectory")
    law = plan.law
    draws = np.random.default_rng(seed).integers(law.denominator, size=n)
    log = Counter(law, n)
    stages = np.empty(n, int)
    offered = np.full(n, d, int)
    done = np.full(n, d, int)
    for i in range(n):
        j = log.caught
        stages[i] = j
        if j < k:
            cut = plan.cuts[i, j]
            for t in range(d):
                if score[i, t] >= cut:
                    offered[i] = t
                    break
        t = offered[i]
        q = None if t == d else choices[i, t]

        def complete(i=i):
            done[i] = d
            return choices[i, d]

        done[i] = t
        z = log.reply(q, complete, lambda _, i=i: int(draws[i]))
        if z != choices[i, done[i]]:
            raise ArithmeticError("Different returned address")
    if log.served != n or log.offered != log.audits + np.sum(done < d):
        raise ArithmeticError("Missing or repeated audit")
    return Actual(stages, offered, done, log.audits, log.caught, log.offered - log.audits)

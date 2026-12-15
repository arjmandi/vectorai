"""From learned jump rates to eventual evidence sets and equal-marginal controls."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from .native import extension

MODELS = ("flow", "matched", "odds", "frequency", "independent")
MINIMUM, MAXIMUM = 2, 4


@dataclass(frozen=True)
class States:
    code: np.ndarray
    items: np.ndarray
    parents: np.ndarray | None


@lru_cache(maxsize=256)
def states(n, r):
    if not 1 <= r <= min(MAXIMUM, n) or n > 62:
        raise ValueError("Check count and state dimensions")
    ids = np.asarray(list(combinations(range(n), r)), "i")
    unit = np.left_shift(np.int64(1), ids)
    code = unit.sum(1)
    sort = np.argsort(code)
    code, ids = code[sort], ids[sort]
    parent = None
    if r > 1:
        lower = states(n, r - 1).code
        parent = lower.searchsorted(code[:, None] - unit[sort])
    return States(code, ids, parent)


def weights(a, law):
    """Marginal inclusion probabilities of a distribution supported on r-subsets."""
    n = len(a)
    out = np.zeros(n)
    for r, mass in law.items():
        ids = states(n, r).items
        for col in ids.T:
            out += np.bincount(col, mass, minlength=n)
    return out


def birth(p, rate):
    """Absorption distribution at each count, computed in jump order."""
    p = np.asarray(p, float)
    n = len(p)
    rate = np.asarray(rate, float)
    if (
        n < 2
        or p.shape != (n,)
        or not np.isfinite(p).all()
        or p.min() <= 0
        or p.max() >= 1
        or rate.shape != (n, n)
        or not np.isfinite(rate).all()
        or not np.all(np.diag(rate) == 0)
        or not np.allclose(rate.sum(1), 1, atol=1e-10)
        or np.any(rate[~np.eye(n, dtype=bool)] <= 0)
    ):
        raise ValueError("Expected positive marginal probabilities and normalized partner rates")
    levels = {1: p / p.sum()}
    for k in range(2, min(n, MAXIMUM) + 1):
        parent = states(n, k - 1)
        here = states(n, k)
        step = rate[parent.items[:, 0]].copy()
        for i in parent.items[:, 1:].T:
            step += rate[i]
        step[np.arange(len(step))[:, None], parent.items] = 0
        step *= (levels[k - 1] / step.sum(1))[:, None]
        out = step[here.parents, here.items].sum(1)
        if abs(out.sum() - 1.0) > 1e-11 or out.min() <= 0:
            raise ArithmeticError("Jump conservation failed")
        levels[k] = out
    return levels


def product(w, r):
    mass = np.prod(w[states(len(w), r).items], axis=1)
    if not np.isfinite(mass).all() or mass.min() <= 0:
        raise ArithmeticError("Numerical error in subset products")
    return mass / mass.sum()


def erase(n, r, mass):
    """Unique additive maximum entropy projection at each count."""
    marginal = weights(range(n), {r: mass})
    w, _, sweeps = extension("partner_field").match(marginal, r, 2e-10, 2000)
    q = product(w, r)
    delta = np.max(np.abs(weights(range(n), {r: q}) - marginal))
    if delta >= 1e-7:
        raise ArithmeticError("Different one-point information")
    return q, delta, sweeps


def distributions(p, rate, count, frequency):
    n = len(p)
    levels = birth(p, rate)
    laws = {k: {} for k in MODELS if k != "independent"}
    errors = []
    count = np.asarray(count[: len(levels) - 1], float)
    frequency = np.asarray(frequency[: len(levels) - 1], float)
    if min(count.min(), frequency.min()) <= 0:
        raise ValueError("Invalid count probabilities")
    count = count / count.sum()
    frequency = frequency / frequency.sum()
    for r, prob in enumerate(count, 2):
        law = levels[r]
        aligned, error, turns = erase(n, r, law)
        odds = product(p / (1.0 - p), r)
        laws["flow"][r] = prob * law
        laws["matched"][r] = prob * aligned
        laws["odds"][r] = prob * odds
        laws["frequency"][r] = frequency[r - 2] * law
        errors.append((r, error, turns, float(law @ np.log(law / aligned))))
    return laws, errors


def subsets(v):
    """Sum a vector over every subset of its last dimension, low bit first."""
    v = np.asarray(v)
    n = v.shape[-1]
    if n > 20:
        raise ValueError("Menu width outside supported range")
    out = np.empty((*v.shape[:-1], 1 << n), dtype=v.dtype)
    out[..., 0] = 0
    for j in range(n):
        pos = 1 << j
        out[..., pos : pos * 2] = out[..., :pos] + v[..., j, None]
    return out


def independent(p, use):
    x = -np.log1p(-p)
    a = subsets(x[use])
    hit = -np.expm1(-a)
    complete = np.exp(np.minimum(0.0, a - x.sum())) * hit
    return np.concatenate([complete, hit])


class Projection:
    """Map all supports to the chosen display alphabet. Preserve outside probability."""

    def __init__(self, n, use):
        use = np.asarray(use)
        if (
            use.ndim != 1
            or len(np.unique(use)) != len(use)
            or not 1 <= len(use) <= min(20, n)
            or use.min() < 0
            or use.max() >= n
        ):
            raise ValueError("Invalid menu alphabet")
        self.v = 1 << len(use)
        remap = np.zeros(n, "i")
        remap[use] = 1 << np.arange(len(use))
        self.terms = {}
        for r in range(MINIMUM, min(n, MAXIMUM) + 1):
            new = remap[states(n, r).items]
            self.terms[r] = (new.sum(1), (new > 0).all(1))

    def solve(self, law):
        mass = np.zeros((2, self.v))
        for r, z in law.items():
            idx, inside = self.terms[r]
            mass[0] += np.bincount(idx[inside], z[inside], minlength=self.v)
            mass[1] += np.bincount(idx, z, minlength=self.v)
        return extension("partner_field").transform(mass).ravel()


def probability(law, n, mask):
    """Mass of a particular nonempty support under the forecast, without inspection of text."""
    target = np.flatnonzero(mask)
    if len(target) not in law:
        return 0.0
    pool = states(n, len(target))
    code = np.sum(1 << target)
    return float(law[len(target)][np.searchsorted(pool.code, code)])

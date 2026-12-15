"""Price the complete tree of possible checks. Only the response callback can reveal evidence."""

from dataclasses import dataclass

import numpy as np

from .native import extension

MODES = ("adaptive", "flat", "batch", "independent")


@dataclass
class Proposal:
    base: np.ndarray
    prob: np.ndarray
    pay: np.ndarray
    delta: np.ndarray
    changed: np.ndarray

    @classmethod
    def from_law(cls, law, rows, cols, width, bonus=0.25):
        if (
            rows.shape != cols.shape
            or np.min(width) < 1
            or np.max(width) > 4
            or width.shape != rows.shape
        ):
            raise ValueError("Check authorized widths")
        base, pay = law.prices(bonus)
        at = (rows, cols, width - 1)
        prob = law.null[at]
        delta = law.prior[rows, cols, None] * (law.positive[at] / prob - 1.0)
        return cls(base[rows, cols], prob, pay[at], delta, law.revised[at] >= law.original[at])

    def take(self, idx):
        return Proposal(
            *(v[idx] for v in (self.base, self.prob, self.pay, self.delta, self.changed))
        )

    def decide(self, cost, observed, horizon=4, mode="adaptive", screen=True):
        if (
            not isinstance(observed, np.ndarray)
            or observed.dtype.kind not in "iu"
            or observed.size < 1
            or observed.min() < -1
            or observed.max() >= self.prob.shape[2]
        ):
            raise ValueError("Check paid marks")
        return extension("inspect_offer").inspect(
            self.base,
            self.prob,
            self.pay,
            self.delta,
            cost,
            observed,
            horizon,
            screen,
            MODES.index(mode),
        )

    def choose(self, seen):
        idx = np.maximum(seen, 0)[:, :, None]
        available = np.where(
            seen < 0, self.base, np.take_along_axis(self.pay, idx, axis=2)[:, :, 0]
        )
        which = available.argmax(1)
        rows = np.arange(len(which))
        response = seen[rows, which]
        upgrade = (response >= 0) & self.changed[rows, which, np.maximum(response, 0)]
        return which, upgrade


@dataclass
class Purchases:
    which: np.ndarray
    upgraded: np.ndarray
    seen: np.ndarray
    step: np.ndarray
    estimate: np.ndarray
    log: np.ndarray


def serve(law, cost, get, horizon=4, mode="adaptive", screen=True):
    n, m = law.base.shape
    obs = np.full((n, m), -1, "i")
    step = np.zeros_like(obs)
    totals = np.zeros((n, 3), "i8")
    initial = np.zeros((n, 4))
    pending = np.arange(n)
    for t in range(m):
        a, b, g = law.take(pending).decide(cost[pending], obs[pending], horizon, mode, screen)
        totals[pending] += g
        if not t:
            initial[:] = b
        i, j = np.nonzero(a)
        if not len(i):
            break
        rows = pending[i]
        assert (obs[rows, j] < 0).all()
        ans = np.asarray(get(rows, j))
        if (
            ans.shape != rows.shape
            or ans.dtype.kind not in "iu"
            or ans.min() < 0
            or ans.max() >= law.prob.shape[2]
        ):
            raise ValueError("Invalid response")
        obs[rows, j] = ans
        step[rows, j] = 1 + t
        if mode in ("batch", "independent"):
            break
        pending = rows
    which, upgrade = law.choose(obs)
    assert np.array_equal(obs >= 0, step > 0)
    return Purchases(which, upgrade, obs, step, initial, totals)

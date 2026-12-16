"""Response law for one purchased passage and the effect of refining its observation."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS
from .opportunity import BINS, signal

ESTIMATES = ("winner", "source", "raw")
STATES = np.arange(BINS)
CELL = {
    1: STATES * 0,
    2: (STATES >= 6).astype(int),
    3: STATES % 3,
    5: STATES // 3,
    15: STATES,
}
PARTITION = {k: (v[:, None] == np.arange(k)).astype(float) for k, v in CELL.items()}
EXACT = CELL[3] == 2


def check_p(p, size=None):
    require(
        p.ndim >= 1
        and (size is None or p.shape[-1] == size)
        and p.size > 0
        and np.isfinite(p).all()
        and p.min() >= 0
        and p.max() <= 1 + 1e-14
        and np.abs(p.sum(-1) - 1).max() < 1e-12,
        "Invalid distribution",
    )
    return p


def check_row(x, n):
    require(
        isinstance(x, np.ndarray)
        and x.shape == (n,)
        and x.dtype.kind in "iu"
        and x.min() >= 0
        and x.max() <= 8,
        "Invalid candidate, use eight to decline",
    )


def categories(y, raw):
    """For supervised training or after all actions have been taken, never in the planner."""
    cheap = np.stack((y["starts"], y["ends"]), axis=-1)
    return signal(cheap, raw)


def neighborhood(z, states):
    require(type(states) is int and states in CELL and z.shape[-1] == 15, "Unknown resolution")
    if states == 15:
        return z
    if states == 1:
        return np.ones((*z.shape[:-1], 1))
    return z @ PARTITION[states]


def reconcile(law, index, match):
    """Enforce P(reply exactly agrees | the nominee wins) from the earlier model."""
    n = len(index)
    require(
        law.shape == (n, 8, 2, 15)
        and match.shape == (n,)
        and np.all(index >= 0)
        and np.all(index < 8)
        and np.all((match >= 0) & (match <= 1)),
        "Bad candidate probabilities",
    )
    p = law.copy()
    i = np.arange(n)
    v = p[i, index, 1]
    for k, target in [(EXACT, match), (~EXACT, 1 - match)]:
        total = v[:, k].sum(1)
        require(np.all(total > 0), "Conditional cell has no mass")
        v[:, k] *= (target / total)[:, None]
    p[i, index, 1] = v
    return check_p(p, 15)


@dataclass(frozen=True)
class Channel:
    prior: np.ndarray
    yes: np.ndarray
    no: np.ndarray

    @property
    def states(self):
        return self.yes.shape[-1]

    def checked(self):
        require(
            self.prior.ndim == 2
            and self.yes.ndim == 3
            and self.no.shape == self.yes.shape
            and self.prior.shape == self.yes.shape[:2]
            and self.states in CELL,
            "Channel dimensions",
        )
        check_p(self.prior)
        check_p(self.yes)
        check_p(self.no)
        return self

    def mixture(self):
        f = self.prior[..., None]
        return f * self.yes + (1 - f) * self.no

    def reduce(self, states):
        require(self.states == 15, "Reduce from full resolution")
        return Channel(
            self.prior, neighborhood(self.yes, states), neighborhood(self.no, states)
        ).checked()

    def cut(self, sl):
        return Channel(self.prior[sl], self.yes[sl], self.no[sl])

    def risk(self, values):
        """Expected gain integrated over all nonnegative prices, versus no response."""
        require(
            self.prior.shape == values.shape and np.isfinite(values).all() and np.min(values) >= 0,
            "Wrong value table",
        )
        q = self.mixture()
        gap = np.square(self.no - q)
        # When a is certain all alternate payoffs are zero. No path exists for q=0.
        factor = np.divide(gap, q, out=np.zeros_like(q), where=q > 0).sum(2)
        square = values**2
        total = np.zeros_like(square)
        total[:, 1:] += np.cumsum(square[:, :-1], axis=1)
        total[:, :-1] += np.cumsum(square[:, 1:][:, ::-1], axis=1)[:, ::-1]
        return 0.5 * factor * total


def channel(est, target, responses, resolution=15):
    require(target in ESTIMATES, "Bad prior")
    use = responses if target == "source" else reconcile(responses, est.pointer, est.same)
    return Channel(getattr(est, target), use[:, :, 1], use[:, :, 0]).checked().reduce(resolution)


def readout(y, purchase, response, states):
    """One local response only where a purchase was made. No other paid fields."""
    n = len(y["question"])
    check_row(purchase, n)
    i = np.flatnonzero(purchase < 8)
    j = purchase[i]
    require(
        states in CELL and response.shape == (len(i), 7) and np.isfinite(response).all(),
        "Invalid first replies",
    )
    z = np.full(n, states, dtype=int)
    if len(i):
        cheap = np.column_stack((y["starts"][i, j], y["ends"][i, j]))
        z[i] = CELL[states][signal(cheap, response)]
    return z


def deliver(y, first, plan, callback):
    """Query only the authorized paid positions, then choose the continuation."""
    n = len(y["question"])
    check_row(first, n)
    require(
        plan.ndim == 2 and plan.shape[0] == n and plan.shape[1] in CELL and plan.dtype == np.uint8,
        "Incorrect masks",
    )
    bought = np.flatnonzero(first < 8)
    target = first[bought].astype(int)
    require(not np.any(plan[bought] & POWERS[target, None]), "Repeat purchase")
    require(not np.any(plan[first == 8]), "Conditional plan without a purchase")
    reply = callback(bought, target) if len(bought) else np.empty((0, 7))
    z = readout(y, first, reply, plan.shape[1])
    mask = np.zeros(n, np.uint8)
    mask[bought] = POWERS[target] | plan[bought, z[bought]]
    return mask, z


def standalone(p, w, b, yes, no, price, allowed=None, mandatory=False):
    """Reference scalar solver supporting smaller instances and independent tests."""
    m, h = yes.shape
    require(
        p.shape == w.shape == (m,)
        and no.shape == (m, h)
        and m <= 8
        and price >= 0
        and b >= 0
        and np.all(w >= 0),
        "Incorrect scalar problem",
    )
    check_p(p)
    check_p(yes)
    check_p(no)
    best = -np.inf if mandatory else b
    item = 8
    plan = np.zeros(h, np.uint8)
    for a in range(m) if allowed is None else allowed:
        q = p[a] * yes[a] + (1 - p[a]) * no[a]
        gain = w[:, None] * no[a] - price * q
        gain[a] = 0
        score = w[a] - price + np.maximum(gain, 0).sum()
        if score > best:
            best = score
            item = a
            plan = ((gain > 0).T @ POWERS[:m]).astype(np.uint8)
    return best, item, plan

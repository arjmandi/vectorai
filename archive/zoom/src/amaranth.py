"""Buy a batch only if every possible subsequent bid sequence still requires it."""

from dataclasses import dataclass

import numpy as np

from .cherry import terminal
from .guten import check
from .native import extension
from .overtake import BONUS, strength
from .tilt import weights

STRATEGIES = ("count", "credit", "mass", "subsets")
PRIMARY = STRATEGIES[-1]


def upper(p, w, missing, paid, next_address, offer, strategy):
    return extension("amaranth").limits(
        p, w, missing, paid, next_address, offer, STRATEGIES.index(strategy)
    )


def commit(board, budget):
    return np.flatnonzero(extension("amaranth").commit(board, budget))


@dataclass
class Reply:
    raw: np.ndarray
    peak: np.ndarray
    nonempty: np.ndarray

    def audit(self, cost):
        n = len(cost)
        check(self.raw.shape == (n, 7) and np.isfinite(self.raw).all())
        check(np.array_equal(self.raw[:, 6], cost))
        check(self.peak.shape == self.nonempty.shape == (n,) and self.nonempty.dtype == bool)
        check((self.peak >= 0).all() and (self.peak <= 1).all())


class Dispatch:
    """No free access to the reader. A round requests at most one new cell per question."""

    def __init__(self, reader, opening, strategy=PRIMARY, audits=False):
        self.reader = reader
        n = reader.n
        self.strategy = strategy
        self.history = [] if audits else None
        self.premium = weights(reader.locator, 2, 8)
        self.bonus = BONUS[4] * np.log(self.premium)
        self.score = np.full((n, 8), -np.inf)
        self.credit = np.zeros((n, 8))
        self.peak = np.full((n, 8), np.nan)
        self.nonempty = np.zeros((n, 8), bool)
        self.posterior = np.full((n, 8), np.nan)
        self.raw = np.full((n, 8, 7), np.nan)
        self.order = np.full((n, 8), -1, "i1")
        self.price = np.zeros((n, 8))
        self.depth = np.zeros(n, int)
        self.next = (reader.p * self.premium).argmax(1)
        self.offers = np.array(opening, float, copy=True)
        self.ceiling = np.full(n, np.inf)
        self.cells = np.zeros((n, 8))
        self.sizes = []
        check(self.offers.shape == (n,) and (self.offers > 0).all())
        self.refresh(np.arange(n))

    def refresh(self, i):
        if not len(i):
            return
        r = self.reader
        # Commitments can overtake one another. Keep the original running minimum.
        self.ceiling[i] = np.minimum(self.ceiling[i], self.offers[i])
        self.cells[i] = upper(
            r.p[i],
            self.premium[i],
            r.missing[i],
            self.credit[i],
            self.next[i],
            self.ceiling[i],
            self.strategy,
        )
        if self.history is not None:
            self.history.append((i.copy(), self.depth[i], self.cells[i]))

    def receive(self, i, j, reply):
        r = self.reader
        d = self.depth[i]
        check(np.all(d < 8) and np.all(self.credit[i, j] == 0))
        reply.audit(r.cost[i, j])
        q = r.x.after(i, j, reply.raw)
        check(q.shape == i.shape and (q > 0).all() and (q < 1).all())
        self.credit[i, j] = (1 - r.p[i, j]) * q / (1 - q)
        self.score[i, j] = r.prior[i, j] + 1.5 * strength(reply.raw) + self.bonus[i, j]
        self.posterior[i, j] = q
        self.peak[i, j] = reply.peak
        self.nonempty[i, j] = reply.nonempty
        self.raw[i, j] = reply.raw
        self.order[i, d] = j
        self.price[i, d] = self.offers[i]
        self.depth[i] += 1
        self.cells[i] = 0
        self.offers[i] = 0
        active = i[self.depth[i] < 8]
        if len(active):
            values = r.bids(
                "trade",
                active,
                self.premium,
                self.credit[active],
                None,
                self.score[active],
                self.bonus,
            )
            self.next[active] = values.argmax(1)
            self.offers[active] = values.max(1) * (0.25 ** (self.depth[active] - 1))
            self.refresh(active[self.offers[active] > 0])

    def run(self, ask, budget):
        check(isinstance(budget, (int, np.integer)) and 0 <= budget <= self.reader.n * 8)
        while budget:
            i = commit(self.cells, int(budget))
            if not len(i):
                check(not np.any(self.cells))
                break
            j = self.next[i]
            check(len(i) <= budget and (self.cells[i, 0] > 0).all())
            reply = ask(i, j)
            self.sizes.append(len(i))
            self.receive(i, j, reply)
            budget -= len(i)
        check(np.array_equal((self.credit > 0).sum(1), self.depth))
        check(sum(self.sizes) == self.depth.sum())
        return self

    def deliver(self, compact_overlap, compact_nonempty):
        return terminal(
            self.reader.p,
            self.posterior,
            weights(self.reader.locator, 2, 32),
            self.credit > 0,
            self.score.argmax(1),
            self.peak,
            self.nonempty,
            compact_overlap,
            compact_nonempty,
        )

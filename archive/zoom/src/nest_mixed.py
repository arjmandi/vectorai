"""Reconcile the independent nonlinear bound and a joint bound using every word allowance."""

import numpy as np

from .nest_cost import Lattice, allot
from .nest_reserve import ReservePlan


class Mixed(ReservePlan):
    def __init__(self, *args, cells=1200000, rounds=2, priority="weight", **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.m != 3
            or cells < 1
            or rounds < 1
            or priority not in ("weight", "mismatch", "cost", "loss", "clash")
        ):
            raise ValueError("Check joint planning controls")
        self.cells = int(cells)
        self.rounds = int(rounds)
        self.priority = priority
        self.lattice = self.states = self.unbuilt = self.final = self.pivots = 0
        self.visited = 0

    def close(self, bound):
        if bound > self.best + self.m * self.tol:
            return False
        self.rest = max(self.rest, bound)
        self.final += 1
        return True

    def push(self, allowed, z, old, upper, k, i):
        if self.close(upper):
            return
        try:
            lat = Lattice(self.t, self.w, self.caps, allowed, z, cells=self.cells)
        except OverflowError:
            self.unbuilt += 1
            lat = None
        center = np.stack([a.shown for a in old])
        chosen = center
        credits = []
        loads = []
        mismatch = np.zeros_like(center)
        for iteration in range(self.rounds):
            now = (
                allot(self.t, self.w, z, chosen) + allot(self.t, self.w, z, chosen, reverse=True)
            ) * 0.5
            credits.append(now)
            if lat is None:
                break
            if iteration >= 2:
                now = np.mean(credits[:-1], axis=0) * 0.5 + now * 0.5
            score = lat.evaluate(now)
            self.lattice += 1
            self.states = max(self.states, lat.work)
            self.visited += lat.work
            upper = min(upper, score.score)
            candidate = score.mask
            current = self.save(candidate)
            if current > score.score + self.margin:
                raise ArithmeticError("Joint affine ceiling missed its own plan")
            if self.close(upper):
                return
            mismatch |= candidate != center
            loads.append(score.forced)
            if np.array_equal(candidate, chosen):
                break
            chosen = candidate

        if loads:
            possible = np.minimum.reduce(loads) > self.best + self.margin
            narrowed = allowed & possible
            if not np.array_equal(narrowed, allowed):
                self.rest = max(self.rest, self.best + self.margin)
                self.screened += int(allowed.sum() - narrowed.sum())
                if not narrowed.any(0).all():
                    return
                # Every eliminated arrival has its own global upper value.
                self.submit(narrowed, old, upper)
                return
        # For a large joint state space, resolve a high-credit conditional choice
        # before materializing the table. On a small table, prioritize disagreements.
        interest = z == 0
        if self.priority == "mismatch" and np.any(interest & mismatch):
            interest &= mismatch
        rates = credits[0]
        if self.priority == "cost":
            rates = rates * np.sqrt(self.t.cost)
        if self.priority == "loss" and len(credits) > 1:
            rates = np.abs(credits[1] - credits[0])
        if self.priority != "clash" and np.max(np.where(interest, rates, 0.0)) > 1.0e-10:
            k, i = np.unravel_index(np.argmax(np.where(interest, rates, 0.0)), rates.shape)
            self.pivots += 1
        super().push(allowed, z, old, upper, k, i)

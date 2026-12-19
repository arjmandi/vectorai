"""Coupled continuous evidence propagation and direct inference on the same pooled bits."""

import numpy as np


def observed(link, active, bits):
    return np.bincount(link[:, active].ravel(), minlength=bits)


def identify(link, y):
    """All compatible binary solutions lie between forced and possible componentwise."""
    possible = np.all(y[link], axis=0)
    count = observed(link, possible, len(y))
    forced = possible & np.any(count[link] == 1, axis=0)
    feasible = np.array_equal(count > 0, y)
    return possible, forced, feasible


def cover(link, y, prior):
    possible, forced, _ = identify(link, y)
    chosen = forced.copy()
    need = y & (observed(link, chosen, len(y)) == 0)
    while need.any():
        gain = need[link].sum(0)
        allowed = possible & ~chosen & (gain > 0)
        if not allowed.any():
            break
        # The prior breaks counts that tie. A selected item can cover at most degree tests.
        score = gain + prior / 100.0
        j = np.where(allowed, score, -np.inf).argmax()
        chosen[j] = True
        need[link[:, j]] = False
    return chosen


class Field:
    def __init__(self, packet, eps=1.0e-5, dtype="f8"):
        self.ids = packet["ids"][:, :2]
        self.method = packet["method"]
        self.pairs = packet["link"]
        self.observation = packet["y"]
        self.selected = packet["selected"]
        self.eps = eps
        self.prior = np.maximum(-12.0, packet["logits"][:, 1] - packet["logits"][:, 0]).astype(
            dtype
        )
        self.initial = np.zeros(self.pairs.shape, dtype=dtype)
        self.calls = 0

    def belief(self, x):
        return self.prior + x.sum(0)

    def transfer(self, x):
        self.calls += 1
        cavity = self.belief(x)[None, :] - x
        negative = -np.logaddexp(0.0, cavity)
        q = np.bincount(self.pairs.ravel(), negative.ravel(), minlength=len(self.observation))
        clean = np.exp(np.minimum(0.0, q[self.pairs] - negative))
        eps = self.eps
        if not 0.0 < eps < 0.5:
            raise ValueError("Invalid noise")
        numer = np.where(self.observation, 1.0 - eps, eps)[self.pairs]
        denom = np.where(
            self.observation[self.pairs],
            1.0 - eps - (1.0 - 2.0 * eps) * clean,
            eps + (1.0 - 2.0 * eps) * clean,
        )
        return (np.log(numer) - np.log(denom)).astype(x.dtype)

    def drift(self, x):
        return self.transfer(x) - x

    def integrate(self, steps=16, time=8.0):
        x = self.initial.copy()
        dt = time / steps
        for _ in range(steps):
            a = self.drift(x)
            b = self.drift(x + dt * 0.5 * a)
            c = self.drift(x + dt * 0.5 * b)
            d = self.drift(x + dt * c)
            x += dt / 6 * (a + 2.0 * (b + c) + d)
        return x

    def predict(self, method=None, steps=16):
        name = method or self.method
        y = self.observation
        if name == "individual":
            if self.selected is None:
                raise ValueError("Missing selected positions")
            flip = np.zeros(len(self.prior), bool)
            flip[self.selected] = y
            return flip
        if self.selected is not None:
            raise ValueError("Individual packet has no group responses")
        if name == "possible":
            return identify(self.pairs, y)[0]
        if name == "forced":
            return identify(self.pairs, y)[1]
        if name == "cover":
            return cover(self.pairs, y, self.prior)
        if name == "field":
            return self.belief(self.integrate(steps)) > 0.0
        count, gain = {
            "bp": (16, 1.0),
            "damped": (32, 0.5),
            "euler": (64, 0.125),
            "once": (1, 1.0),
        }[name]
        x = self.initial.copy()
        for _ in range(count):
            x += gain * (self.transfer(x) - x)
        return self.belief(x) > 0.0

    def output(self, mask):
        return self.ids[np.arange(len(self.ids)), mask.astype(int)]

"""Reverse a depth schedule while preserving the forcing measure at the endpoint."""

import math

import torch
from numpy.polynomial.legendre import leggauss
from relation_law import DEPTH, WEIGHT, Flow

PROFILES = ("full", "flat", "fall", "rise")


def strength(profile, r):
    if not 0 <= r <= 1:
        raise ValueError("Phase outside [0,1]")
    if profile == "full":
        return WEIGHT
    if profile == "flat":
        return WEIGHT / 2
    if profile == "fall":
        return WEIGHT * (1 - r)
    if profile == "rise":
        return WEIGHT * r
    raise ValueError("Unknown gain schedule")


def phase(t):
    return math.expm1(t) / math.expm1(DEPTH)


class Schedule(Flow):
    """The guide is fixed by the local observations. No direct diagonal feedback."""

    def __init__(self, pkt, p, public, dtype=torch.float64, *, moving_query=False):
        super().__init__(pkt, p, public, dtype=dtype)
        self.moving_query = moving_query
        self.guide = self.states(self.local).unsqueeze(0)
        self.smallest = 1.0
        self.sum_error = 0.0

    def terms(self, q):
        self.calls += 1
        self.smallest = min(self.smallest, float(q.min()))
        self.sum_error = max(self.sum_error, float((q.sum(-1) - 1.0).abs().max()))
        x = self.states(q).unsqueeze(0)
        message = self.net(
            x if self.moving_query else self.guide, self.center.unsqueeze(0), x, self.graph
        )
        score = torch.bmm(self.directions, message[0].unsqueeze(-1)).squeeze(-1)
        return self.like + self.prior(q).clamp_min(1.0e-30).log(), score

    def prob(self, terms, a):
        base, signal = terms
        return (base + a * signal).masked_fill(~self.valid, -torch.inf).softmax(-1)

    def transfer(self, q, profile, r):
        return self.prob(self.terms(q), strength(profile, r))

    def evolve(self, profile, n=8):
        if n < 1:
            raise ValueError("Missing steps")
        q = self.local
        h = DEPTH / n

        def drift(x, t):
            return self.transfer(x, profile, phase(t)) - x

        for j in range(n):
            t0 = DEPTH * j / n
            mid = DEPTH * (j + 0.5) / n
            t1 = DEPTH * (j + 1) / n
            a = drift(q, t0)
            b = drift(q + h * a / 2, mid)
            c = drift(q + h * b / 2, mid)
            d = drift(q + h * c, t1)
            q = q + (h / 6) * (a + 2 * b + 2 * c + d)
        return q

    def frozen(self, profile, n=24):
        xs, ws = leggauss(n)
        terms = self.terms(self.local)
        if profile in ("flat", "full"):
            return self.mix(self.prob(terms, strength(profile, 0.5)))
        y = torch.zeros_like(self.local)
        for x, w in zip(xs, ws, strict=True):
            y += (w * 0.5) * self.prob(terms, strength(profile, float(0.5 * (1 + x))))
        return self.mix(y)

    def mix(self, y):
        return math.exp(-DEPTH) * self.local - math.expm1(-DEPTH) * y

    def cascade(self, profile, n=8, clock="phase"):
        if n < 1 or clock not in ("phase", "time"):
            raise ValueError("Missing or invalid stages")
        q = self.local
        total = math.expm1(DEPTH)
        for j in range(n):
            if clock == "phase":
                r = (j + 0.5) / n
                gain = total / (n + total * (j + 1))
            else:
                r = phase(DEPTH * (j + 0.5) / n)
                gain = -math.expm1(-DEPTH / n)
            q = q + gain * (self.transfer(q, profile, r) - q)
        return q


def distribution(pkt, p, public, profile, mode, n=8, dtype=torch.float64):
    with torch.inference_mode():
        model = Schedule(pkt, p, public, dtype)
        if mode == "field":
            q = model.evolve(profile, n)
        elif mode == "frozen":
            q = model.frozen(profile, n)
        elif mode == "one":
            q = model.transfer(model.local, profile, 0.5)
        elif mode in ("time", "phase"):
            q = model.cascade(profile, n, mode)
        else:
            raise ValueError("Unknown comparison")
        low = min(model.smallest, float(q.min()))
        gap = max(model.sum_error, float((q.sum(-1) - 1.0).abs().max()))
        if not torch.isfinite(q).all() or low < -1.0e-6 or gap > 1.0e-5:
            raise ValueError("Numerical probability invalid")
        return q.numpy(), dict(calls=model.calls, minimum=low, sum_error=gap)

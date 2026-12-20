"""Piecewise evolution of log prior messages as charged signs arrive.

All query, key and value vectors are recomputed from the current sites at
every right-hand-side evaluation. The graph is fixed by paid region order.
"""

import math

import numpy as np
import torch
from cavity_law import Cavity
from relation_law import WEIGHT

PROGRAMS = ("prior", "single", "frozen", "stack", "phase", "tied", "reset", "field")


class Filter:
    def __init__(self, empty, p, public, dtype=torch.float32):
        if np.count_nonzero(empty["signs"]):
            raise ValueError("Initialize with paid regions only")
        blank = dict(empty, log_likelihood=np.zeros_like(empty["log_likelihood"]))
        m = Cavity(blank, p, public, dtype, moving_query=True)
        self.model = m
        # The additive constant is immaterial. Choose a centered representative.
        prior = m.p0.clamp_min(1.0e-30).log()
        self.start = self.center(torch.cat((prior, prior[m.src])))
        self.count = 0

    def center(self, z):
        valid = self.model.valid
        x = z.masked_fill(~valid, 0.0)
        return (x - x.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)).masked_fill(~valid, 0.0)

    def attach(self, loglike):
        m = self.model
        if loglike.shape != m.p0.shape or not np.isfinite(loglike).all():
            raise ValueError("Invalid accumulated evidence")
        a = torch.as_tensor(loglike, dtype=self.start.dtype)
        return torch.cat((a, a[m.src]))

    def posterior(self, z, obs):
        return (z + obs).masked_fill(~self.model.valid, -torch.inf).softmax(-1)

    def transfer(self, z, obs):
        self.count += 1
        sites = self.posterior(z, obs)
        count, att = self.model.terms(sites)
        return self.center(count + WEIGHT * att)

    def drift(self, z, obs):
        return self.transfer(z, obs) - z

    def rk(self, z, obs, t, n):
        dt = t / n
        for _ in range(n):
            a = self.drift(z, obs)
            b = self.drift(z + (0.5 * dt) * a, obs)
            c = self.drift(z + (0.5 * dt) * b, obs)
            d = self.drift(z + dt * c, obs)
            z = z + (dt / 6) * (a + 2 * b + 2 * c + d)
        return z

    def advance(self, program, z, obs, t=1.0, steps=2):
        if program not in PROGRAMS or t <= 0 or steps < 1:
            raise ValueError("Invalid policy")
        if program == "prior":
            return self.start
        if program == "field":
            return self.rk(z, obs, t, steps)
        if program == "single":
            return self.transfer(z, obs)
        if program == "frozen":
            return z - math.expm1(-t) * self.drift(z, obs)
        if program == "reset":
            z = self.start
        n = 4 if program == "stack" else 4 * steps
        for j in range(n):
            gain = -math.expm1(-t / n)
            if program == "stack":
                gain = 1.0
            elif program == "phase":
                r = math.expm1(t)
                gain = r / (n + (j + 1) * r)
            z = z + gain * self.drift(z, obs)
        return z

    def forecast(self, program, z, loglike, *, t=1.0, steps=2):
        obs = self.attach(loglike)
        out = self.advance(program, z, obs, t, steps)
        q = self.posterior(out, obs)[: self.model.n]
        if not torch.isfinite(q).all() or not torch.isfinite(out).all():
            raise ValueError("Nonfinite state")
        return out, q.numpy()

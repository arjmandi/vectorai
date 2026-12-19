"""Coupled evolution on a simplex of public directions, with a contextual state lift."""

import math

import torch
from relation_attention import features, geometry, network
from turn_wire import posterior as repeated

OLD = ("row", "once", "fast", "repeat")
NEW = ("prior", "position", "copy", "text", "single", "frozen", "stack", "deep", "tied", "field")
WEIGHT = 0.7
TEMPER = 0.75
DEPTH = 3.0
STEPS = 4


def model(d, bank):
    return network(bank), features(d, bank), torch.as_tensor(bank["news_prior"])


class Flow:
    def __init__(self, pkt, p, public, *, weight=WEIGHT, temper=TEMPER, dtype=torch.float32):
        net, f, counts = public
        self.net = net if dtype == torch.float32 else network_cast(net, dtype)
        g = pkt["g"]
        self.g = torch.from_numpy(g.astype(int))
        self.rows = torch.from_numpy(p["groups"][g].astype(int))
        self.directions = f[self.rows].to(dtype)
        self.valid = self.rows > 0
        self.center = self.directions.sum(1) / self.valid.sum(1)[:, None]
        self.graph = geometry(len(g))
        self.rate = float(pkt["alpha"])
        self.weight = weight
        self.like = torch.as_tensor(pkt["log_likelihood"], dtype=dtype)
        prior = counts[self.g].to(dtype) * temper
        self.p0 = prior.masked_fill(~self.valid, -torch.inf).softmax(-1)
        self.local = (self.like + prior).masked_fill(~self.valid, -torch.inf).softmax(-1)
        self.calls = 0
        self.segment_count = len(p["groups"])

    def states(self, q):
        return torch.bmm(q[:, None, :], self.directions).squeeze(1)

    def prior(self, q):
        counts = q.new_zeros(self.segment_count, q.shape[1])
        counts.index_add_(0, self.g, q)
        incoming = counts[self.g] - q
        return self.rate * self.p0 + incoming.clamp_min(0.0)

    def message(self, q):
        x = self.states(q).unsqueeze(0)
        m = self.net(x, self.center.unsqueeze(0), x, self.graph)
        return torch.bmm(self.directions, m[0].unsqueeze(-1)).squeeze(-1)

    def target(self, q, *, copy=True, content=True):
        self.calls += 1
        evidence = self.prior(q) if copy else self.p0
        scores = self.like + evidence.clamp_min(1.0e-30).log()
        if content:
            scores = scores + self.weight * self.message(q)
        return scores.masked_fill(~self.valid, -torch.inf).softmax(-1)

    def drift(self, q, **options):
        return self.target(q, **options) - q

    def integrate(self, steps=STEPS, depth=DEPTH, **options):
        x = self.local
        dt = depth / steps
        for _ in range(steps):
            a = self.drift(x, **options)
            b = self.drift(x + 0.5 * dt * a, **options)
            c = self.drift(x + 0.5 * dt * b, **options)
            d = self.drift(x + dt * c, **options)
            x = x + dt / 6 * (a + 2 * (b + c) + d)
        return x

    def solve(self, method, steps=STEPS, depth=DEPTH):
        q = self.local
        if method == "prior":
            return q
        if method == "position":
            # Remove individual signs from all sources of context. Keep the region sequence.
            return self.target(self.valid.to(q.dtype) / self.valid.sum(1)[:, None], copy=False)
        if method == "single":
            return self.target(q)
        if method == "frozen":
            return q + (1.0 - math.exp(-depth)) * self.drift(q)
        if method in ("stack", "deep", "tied"):
            k = {"stack": 4, "deep": 8, "tied": 16}[method]
            rate = 1.0 if method == "stack" else depth / k
            for _ in range(k):
                q = q + rate * self.drift(q)
            return q
        if method in ("copy", "text", "field"):
            return self.integrate(steps, depth, content=method != "copy", copy=method != "text")
        raise ValueError("Unknown reader")


def network_cast(net, dtype):
    import copy

    return copy.deepcopy(net).to(dtype=dtype)


def posterior(pkt, p, public, method=None, **options):
    mode = method or pkt["method"]
    if mode in OLD:
        return repeated(pkt, p, "field" if mode == "repeat" else mode)
    with torch.inference_mode():
        field = Flow(pkt, p, public, **options)
        q = field.solve(mode)
        if not (
            torch.isfinite(q).all() and q.min() >= -1.0e-6 and (q.sum(1) - 1).abs().max() <= 1.0e-5
        ):
            raise ValueError("Nonprobability solution")
    return q.numpy(), field.calls

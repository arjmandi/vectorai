"""Coupled correction of a public contextual projection. No input document paths."""

import numpy as np
from qa_wire import measure, observe, parse

WINDOW = 128
LAYERS = 3
PARAMS = (
    (3.0, 0.8, 1.0, 1.0),
    (2.0, 0.4, 0.5, 1.0),
    (4.0, 0.3, 1.0, 1.0),
    (3.0, 0.8, 0.5, 0.5),
)


def probability(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def context(model, x):
    """Fixed three-block attention operator evaluated on an evolving mixed input."""
    import torch

    with torch.inference_mode():
        net = model.bert
        e = net.embeddings.word_embeddings.weight
        n = len(x)
        batch = (n + WINDOW - 1) // WINDOW
        lengths = torch.tensor([WINDOW] * (batch - 1) + [n - WINDOW * (batch - 1)])
        width = min(n, WINDOW) + 2
        a = torch.zeros(batch, width, e.shape[1], dtype=e.dtype)
        a[:, 0] = e[101]
        for j, r in enumerate(lengths.tolist()):
            a[j, 1 : 1 + r] = torch.from_numpy(x[j * WINDOW : j * WINDOW + r])
            a[j, 1 + r] = e[102]
        types = torch.ones(batch, width, dtype=torch.long)
        types[:, 0] = 0
        h = net.embeddings(inputs_embeds=a, token_type_ids=types)
        pad = torch.arange(width)[None, :] >= lengths[:, None] + 2
        mask = pad[:, None, None, :].to(h.dtype) * torch.finfo(h.dtype).min
        for layer in net.encoder.layer[:LAYERS]:
            h = layer(h, attention_mask=mask)[0]
        return h[:, 1:-1].reshape(-1, e.shape[1])[:n].contiguous().numpy()


def mix(w, bank):
    return np.einsum("nk,nkd->nd", w, bank, optimize=False)


class Equation:
    def __init__(self, wire, p, model, params=None):
        if wire[:4] == b"VAQ1":
            from qa_rate import parse as parse_active

            self.method, self.profile, self.g, self.b = parse_active(wire, p)
        else:
            self.method, self.profile, self.g, self.b = parse(wire)
        self.model = model
        self.p = p
        self.bank = p["inputs"][self.g]
        self.valid = p["valid"][self.g]
        self.pos = p["expected"][self.g]
        self.prior = p["prior"][self.g]
        self.slope, self.strength, self.weight, self.temp = (
            PARAMS[self.profile] if params is None else params
        )
        self.x0 = self.score(0.0)
        self.rhs_calls = 0

    def score(self, bias):
        margins = self.slope * self.b[:, None, :] * (self.pos + bias)
        likelihood = -np.logaddexp(0.0, -margins).sum(2)
        return np.where(self.valid, (likelihood + self.strength * self.prior) / self.temp, -1.0e3)

    def inputs(self, x):
        return mix(probability(x), self.bank)

    def lift(self, x):
        return context(self.model, self.inputs(x))

    def message(self, x):
        self.rhs_calls += 1
        z = self.lift(x)
        a = measure(observe(z, self.p), self.g, self.p)
        delta = a - mix(probability(x), self.pos)
        return self.score(self.weight * delta[:, None, :])

    def f(self, x):
        return self.message(x) - x

    def integrate(self, steps=4, horizon=2.0):
        x = self.x0
        step = horizon / steps
        for _ in range(steps):
            a = self.f(x)
            b = self.f(x + a * (step / 2))
            c = self.f(x + b * (step / 2))
            d = self.f(x + c * step)
            x = x + (a + 2 * (b + c) + d) * (step / 6)
        return x

    def direct(self, n, mix_rate=1.0):
        x = self.x0
        for _ in range(n):
            x = (1 - mix_rate) * x + mix_rate * self.message(x)
        return x

    def endpoint(self, steps=4):
        if self.method == "ode":
            return self.integrate(steps)
        if self.method == "local":
            return self.x0
        if self.method == "unigram":
            return np.where(self.valid, self.prior, -1.0e3)
        if self.method == "prior":
            return np.where(self.valid, 0.0, -1.0e3)
        n, rate = {"one": (1, 1.0), "half": (1, 0.5), "repeat": (4, 0.5), "depth": (16, 0.125)}[
            self.method
        ]
        return self.direct(n, rate)


def solve(w, p, model, steps=4):
    field = Equation(w, p, model)
    return field.lift(field.endpoint(steps=steps))

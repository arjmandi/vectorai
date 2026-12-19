"""Directional cavity messages. The same factors support direct and continuous readers."""

import numpy as np
from qa_flow import probability
from surface_wire import hops

K = 10


def local(p, g, s, slope):
    signed = p["expected"][g] * s[:, None, :]
    # Remove the constant for all unmeasured projections.
    ll = -(np.logaddexp(0.0, -slope * signed) - np.log(2.0)).sum(2)
    return np.where(p["valid"][g], ll + p["prior"][g], -1.0e6)


def pairs(expected, edges, slope):
    n, _, r = edges.shape
    out = []
    for j, k in enumerate(hops(n)):
        i = 16 * j + np.arange(r)
        a = expected[..., i] - expected[..., i + 4]
        b = expected[..., i + 8] + expected[..., i + 12]
        dist = (a[:, :, None, :] + np.roll(b, -k, axis=0)[:, None, :, :]) * 0.5
        logk = -np.logaddexp(0.0, -slope * edges[:, j, None, None, :] * dist).sum(3)
        out.append(logk - logk.max((1, 2), keepdims=True))
    return np.stack(out, axis=1)


class Field:
    """m[i,j,0] arrives at i from i+k. m[i,j,1] arrives at i+k from i."""

    def __init__(self, p, packet, dtype="f4"):
        g = packet["g"]
        self.method = packet["method"]
        self.soft = packet["soft"]
        self.hops = hops(len(g))
        self.r = packet["edges"].shape[-1]
        slope = packet["slope"]
        scores = local(p, g, packet["signs"], slope)
        idx = np.argsort(-scores, axis=1, kind="stable")[:, :K]
        blk = g[:, None], idx
        self.ids = p["groups"][blk]
        self.base = np.take_along_axis(scores, idx, axis=1).astype(dtype)
        self.logk = pairs(p["expected"][blk], packet["edges"], slope).astype(dtype)
        self.kernel = np.exp(np.maximum(self.logk, -70.0))
        self.initial = np.zeros((*self.logk.shape[:2], 2, self.ids.shape[1]), dtype=dtype)
        self.calls = 0

    def belief(self, x):
        z = self.base.copy()
        for j, k in enumerate(self.hops):
            z += x[:, j, 0] + np.roll(x[:, j, 1], k, axis=0)
        return z

    def transfer(self, x, name="sum"):
        z = self.belief(x)
        out = np.empty_like(x)
        self.calls += 1
        for j, k in enumerate(self.hops):
            a = z - x[:, j, 0]
            b = np.roll(z, -k, axis=0) - x[:, j, 1]
            if name == "sum":
                matrix = self.kernel[:, j]
                out[:, j, 0] = np.log(
                    np.maximum(1.0e-31, np.einsum("nik,nk->ni", matrix, probability(b)))
                )
                out[:, j, 1] = np.log(
                    np.maximum(1.0e-31, np.einsum("nik,ni->nk", matrix, probability(a)))
                )
            elif name == "max":
                out[:, j, 0] = (self.logk[:, j] + b[:, None, :]).max(2)
                out[:, j, 1] = (self.logk[:, j] + a[:, :, None]).max(1)
            elif name == "mean":
                matrix = self.logk[:, j]
                out[:, j, 0] = np.einsum("nik,nk->ni", matrix, probability(b))
                out[:, j, 1] = np.einsum("nik,ni->nk", matrix, probability(a))
            elif name == "full":
                matrix = self.logk[:, j]
                out[:, j, 0] = np.einsum("nik,nk->ni", matrix, probability(np.roll(z, -k, axis=0)))
                out[:, j, 1] = np.einsum("nik,ni->nk", matrix, probability(z))
            else:
                raise ValueError(name)
        return out - out.max(3, keepdims=True)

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

    def endpoint(self, mode=None, steps=16):
        kind = mode or self.method
        if kind == "row" or not self.r:
            return self.base
        if kind in ("field", "rk"):
            return self.belief(self.integrate(steps))
        count, rate, name = {
            "once": (1, 1.0, "sum"),
            "twice": (2, 1.0, "sum"),
            "bp": (16, 1.0, "sum"),
            "damped": (32, 0.5, "sum"),
            "euler": (64, 0.125, "sum"),
            "map": (32, 0.5, "max"),
            "mean": (32, 0.5, "mean"),
            "mf": (32, 0.5, "full"),
        }[kind]
        x = self.initial.copy()
        for _ in range(count):
            x += rate * (self.transfer(x, name) - x)
        return self.belief(x)

    def selected(self, z):
        return self.ids[np.arange(len(z)), z.argmax(1)]


def lift(field, z, model):
    from surface_public import context, embeddings

    v = embeddings(model)
    if field.soft:
        x = np.einsum("nk,nkd->nd", probability(z), v[field.ids])
    else:
        x = v[field.selected(z)]
    return context(model, x)

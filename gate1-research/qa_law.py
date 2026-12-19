"""Fitted categorical dynamics and direct attention controls with the same observations."""

import numpy as np
from qa_conditional import Candidate
from qa_flow import probability


def features(f, probes=None):
    """Fixed smooth basis in signed distances. A zero measurement contributes no contrast."""
    local = f.pos * f.b[:, None, :]
    terms = [f.prior]
    for coef in (1.0, 3.0, 7.0):
        terms.append(-np.logaddexp(0.0, -coef * local).sum(2))
    if probes is not None:
        alt = probes * f.b[:, None, :]
        for coef in (3.0, 7.0, 15.0, 32.0, 64.0):
            terms.append(-np.logaddexp(0.0, -coef * alt).sum(2))
    a = np.stack(terms, -1)
    return a - a.mean(1, keepdims=True)


def scores(phi, theta):
    # Bound logits uniformly while preserving rankings near the maximum.
    z = phi @ theta
    return np.maximum(-80.0, z - z.max(1, keepdims=True))


class Calibrated(Candidate):
    def __init__(self, wire, p, model, laws):
        super().__init__(wire, p, model)
        self.laws = laws
        self.x0 = scores(features(self), laws["local"])
        self.gain = laws.get("field")

    def predict(self, x, weight):
        return scores(features(self, self.response(x)), weight)

    def message(self, x):
        return self.predict(x, self.gain)

    def result(self, kind=None, steps=2, horizon=3.0):
        name = (self.method if kind is None else kind).removesuffix("_hard")
        if name == "local":
            return self.x0
        if name == "once":
            return self.predict(self.x0, self.laws["once"])
        if name == "one":
            u = self.predict(self.x0, self.laws["field"])
            return u + (self.x0 - u) * np.exp(-horizon)
        if name == "stack":
            x = self.x0
            for j in range(4):
                x = self.predict(x, self.laws[("once" if j == 0 else f"layer{j}")])
            return x
        if name == "fixed":
            self.gain = self.laws["once"]
            return self.direct(4)
        if name == "tied":
            self.gain = self.laws["tied"]
            return self.direct(4, 0.75)
        if name == "deep":
            self.gain = self.laws["deep"]
            return self.direct(8, horizon / 8)
        if name == "field":
            self.gain = self.laws["field"]
            return self.integrate(steps=4, horizon=horizon)
        if name == "iter16":
            self.gain = self.laws["field"]
            return self.direct(16, horizon / 16)
        if name == "ode":
            self.gain = self.laws["field"]
            return self.integrate(steps=steps, horizon=horizon)
        if name == "depth":
            self.gain = self.laws["field"]
            return self.direct(8, horizon / 8)
        if name == "prior":
            return np.where(self.valid, self.prior, -1.0e3)
        raise ValueError(f"Unknown endpoint {name}")

    def entropy(self, x):
        prob = probability(x)
        return -np.mean((prob * np.log(np.maximum(prob, 1e-10))).sum(1))

    def solve(self, **params):
        raw = params.get("kind", self.method)
        z = self.result(**params)
        return self.hard_lift(z) if raw.endswith("_hard") else self.lift(z)

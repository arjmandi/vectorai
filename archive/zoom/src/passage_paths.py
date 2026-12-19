"""Conditional evidence paths, posterior address shares and a priced release field.

The optional fitting code uses Torch. This reader needs only NumPy, SciPy and the
small native module. All reported bounds concern this model's posterior utility.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .native import extension


def potentials(params, local, channels, mean, scale, kind="path", permutation=None):
    """NumPy inference from the fitted parameters, without reference addresses."""
    x = np.asarray(local, "f")
    if (
        x.ndim != 3
        or channels.ndim != 4
        or channels.shape[:2] != x.shape[:2]
        or min(channels.shape) <= 0
        or channels.shape[-1] != 4
        or not np.isfinite(x).all()
        or not np.isfinite(channels).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Check address features and channel axes")
    x = np.clip((x - mean) / scale, -6, 6)
    u = channels.astype("f") * 0.1

    def linear(a, name):
        res = a @ params[name + ".weight"].T
        return res + params.get(name + ".bias", 0.0)

    for name in ("local.0", "local.2"):
        x = linear(x, name)
        x *= expit(x)
    prior = linear(x, "local.4")[..., 0] + 0.12 * linear(u, "start")[..., 0].sum(-1)
    delta = linear(u, "step") + params["steep"] * np.maximum(0, linear(u, "boost"))
    response = 1.25 * np.tanh(delta[..., 0] / 1.25)
    if kind == "direct":
        prior = prior + response.sum(-1)
        response = np.zeros_like(response)
    elif kind == "pool":
        response = np.broadcast_to(response.mean(-1, keepdims=True), response.shape)
    elif kind == "disorder":
        if (
            permutation is None
            or permutation.shape != (len(u), u.shape[2])
            or not np.all(np.sort(permutation, axis=-1) == np.arange(u.shape[2]))
        ):
            raise ValueError("Incorrect query order")
        response = np.take_along_axis(response, permutation[:, None, :], axis=-1)
    elif kind != "path":
        raise ValueError("Unknown observation rule")
    p = softmax((18 * np.tanh(prior / 18)).astype("d"), axis=1)
    if not np.isfinite(p).all() or not np.isfinite(response).all():
        raise ValueError("Nonfinite potential")
    return p, response.astype("d")


def _probability(p):
    p = np.asarray(p, dtype="d")
    if p.ndim != 1 or not p.size or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=0, atol=2e-6):
        raise ValueError("Invalid probability")
    return np.ascontiguousarray(p / p.sum())


class Paths:
    def __init__(self, prior, response, probability):
        p = _probability(prior)
        q = _probability(probability)
        self.n = len(p)
        self._native = extension("passages").Law(p, np.ascontiguousarray(response, dtype="d"), q)
        self.z = self._native.normalizers()
        self.share = self._native.credit()

    def inclusion(self):
        return self._native.inclusion()

    def prefix(self, selection, weight=1.0):
        """Posterior utility at each prefix, including the empty prefix."""
        ids = np.asarray(selection)
        if (
            ids.ndim != 1
            or (ids.size and ids.dtype.kind not in "ui")
            or np.any(ids < 0)
            or np.any(ids >= self.n)
            or not 0 <= weight <= 1
        ):
            raise ValueError("Check address list and mixture")
        ids = np.ascontiguousarray(ids, dtype="i")
        complete = self._native.prefix(ids)
        if weight != 1:
            complete = weight * complete + (1 - weight) * np.cumsum(self.share[ids])
        return np.r_[0.0, complete]


@dataclass
class FieldStep:
    round: int
    credit: np.ndarray
    slope: np.ndarray
    order: np.ndarray
    values: np.ndarray
    losses: np.ndarray
    gap: float
    worst: float

    def at(self, price):
        """Return the chosen set and an upper bound on loss in priced utility."""
        if not np.isfinite(price):
            raise ValueError("Expected finite price")
        k = int(np.sum(self.slope > price))
        return self.order[:k], float(self.losses[k])


def inspect(law, price_credit, cost, weight, step):
    rate = price_credit / cost
    order = np.argsort(-rate, kind="stable")
    values = law.prefix(order, weight)
    attainable = np.r_[0.0, np.cumsum(price_credit[order])]
    loss = attainable - values
    other = np.empty_like(price_credit)
    other[order] = np.diff(values)
    gap = float((price_credit - other) @ rate)
    if gap < -1e-8 * np.max(rate) or abs(loss[-1]) > 1e-8 or loss.min() < -1e-8:
        raise ArithmeticError("Broken credit inequality")
    # Include partial tie blocks for a conservative bound on all price settings.
    account = FieldStep(
        step,
        price_credit.copy(),
        rate,
        order,
        values,
        np.maximum(0, loss),
        max(0, gap),
        float(loss.max()),
    )
    return account, other


def solve(law, cost=None, weight=1.0, steps=24, tolerance=0.0, correct=24):
    """Yield the initial state and successive convex updates.

    Start with equal shares per segment, an admissible credit vector. Each new
    vertex awards each path to its latest member. Optimize within the encountered
    convex hull by line search and, optionally, pairwise corrective transfers.
    """
    if not (0 <= weight <= 1 and steps >= 0 and 0 <= correct and 0 <= tolerance <= 1):
        raise ValueError("Bad optimization options")
    c = np.ones(law.n) if cost is None else np.asarray(cost, "d")
    if c.shape != (law.n,) or not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("Positive costs required")
    x = law.share.copy()
    basis = np.empty((steps + 1, law.n))
    basis[0] = x
    mixture = np.zeros(steps + 1)
    mixture[0] = 1.0
    gram = np.zeros((steps + 1, steps + 1))
    gram[0, 0] = x @ (x / c)
    for it in range(steps + 1):
        state, y = inspect(law, x, c, weight, it)
        yield state
        if it == steps or state.worst <= tolerance or state.gap <= 1e-15 * np.max(state.slope):
            return
        d = y - x
        alpha = min(1.0, state.gap / (d @ (d / c)))
        if not correct:
            x = x + alpha * d
            continue
        n = it + 2
        basis[n - 1] = y
        gram[:n, n - 1] = gram[n - 1, :n] = basis[:n] @ (y / c)
        a = mixture[:n]
        a *= 1.0 - alpha
        a[-1] = alpha
        g = gram[:n, :n]
        gradient = g @ a
        for _ in range(correct):
            i = int(np.where(a > 0, gradient, -np.inf).argmax())
            j = int(gradient.argmin())
            advantage = gradient[i] - gradient[j]
            if advantage <= 1e-14 * np.max(state.slope):
                break
            den = g[i, i] + g[j, j] - 2 * g[i, j]
            moved = a[i] if den <= 0 else min(a[i], advantage / den)
            a[i] -= moved
            a[j] += moved
            gradient += moved * (g[j] - g[i])
        x = a @ basis[:n]

"""Change the mass of *observations*, keeping actual source addresses and replies fixed."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .guten import check


def dice(counts):
    """F1 with multiplicities. Empty against empty gets zero, as in answer evaluation."""
    n = len(counts)
    lengths = np.array([sum(v.values()) for v in counts], dtype="d")
    incidence = {}
    for i, bag in enumerate(counts):
        for k, r in bag.items():
            check(int(r) == r and r >= 1)
            for slot in range(int(r)):
                incidence.setdefault((k, slot), []).append(i)
    x = np.zeros((n, len(incidence)), dtype="d")
    for j, idx in enumerate(incidence.values()):
        x[idx, j] = 1
    check(np.array_equal(x.sum(1), lengths))
    total = lengths[:, None] + lengths[None, :]
    return (2 * (x @ x.T)) / np.maximum(total, 1)


def coordinates(sets):
    """Dice for addressed words through a cell partition, without a book-sized array."""
    n = len(sets)
    ends = sorted({x for row in sets for a, b in row for x in (a, b)})
    if len(ends) < 2:
        check(all(not s for s in sets))
        return np.zeros((n, n))
    index = {x: i for i, x in enumerate(ends)}
    delta = np.zeros((n, len(index)), dtype="d")
    for i, row in enumerate(sets):
        for a, b in row:
            check(a < b and a >= 0)
            delta[i, index[a]] += 1
            delta[i, index[b]] -= 1
    active = np.cumsum(delta, axis=1)
    check(((active == 0) | (active == 1)).all() and (active[:, -1] == 0).all())
    active = active[:, :-1]
    measured = active * np.diff(ends)
    sizes = measured.sum(1)
    return 2 * (measured @ active.T) / np.maximum(1, sizes[None, :] + sizes[:, None])


def agreement(answers):
    code = {}
    labels = np.array([code.setdefault(tuple(a), len(code)) for a in answers], "i")
    valid = np.array([bool(a) for a in answers])
    same = ((labels[:, None] == labels[None, :]) & valid[:, None]).astype("d")
    mult = np.bincount(labels)[labels]
    return dice([Counter(a) for a in answers]), same, mult


def normalize(mass):
    check(mass.ndim == 1 and (mass > 0).all() and np.isfinite(mass).all())
    return mass / mass.sum()


def expect(p, value):
    return np.einsum("...j,...j->...", p, value)


def intervention(mass, s, t):
    """Row i shifts the visibility of observations sharing content with display i."""
    p = normalize(mass)
    check(s.shape == (len(p), len(p)) and (s >= 0).all() and (s <= 1).all() and np.isfinite(t))
    return softmax(np.log(p)[None, :] - t * s, axis=1)


@dataclass(frozen=True)
class Derivative:
    mean: np.ndarray
    slope: np.ndarray
    curvature: np.ndarray


def derivative(p, s, y):
    # At any fixed time, with p already tilted. p may also be one common row.
    center = s - expect(p, s)[:, None]
    mean = expect(p, y)
    residual = y - mean[:, None]
    slope = -expect(p, center * residual)
    curvature = expect(p, center**2 * residual)
    return Derivative(mean, slope, curvature)


def bins(p, s, y, b):
    mask = s >= b
    pro = p * mask
    con = p * (~mask)

    def value(weights):
        w = weights.sum(1)
        return w, expect(weights, y) / np.maximum(w, 1e-14)

    v, a = value(pro)
    u, c = value(con)
    check(np.allclose(u + v, 1.0))
    return v, a, c, (a - c) * ((u > 0) & (v > 0))


def transition(edges):
    check(len(edges) == 2 and edges[0].shape[1] == edges[1].shape[0])
    sizes = [len(v) for v in edges] + [edges[-1].shape[1]]
    ix = np.cumsum([0] + sizes)
    n = ix[-1]
    p = np.zeros((n, n))
    for j, e in enumerate(edges):
        first, second, stop = ix[j : j + 3]
        p[first:second, second:stop] = e
        p[second:stop, first:second] = e.T
    check((p >= 0).all())
    empty = p.sum(1) == 0
    p[empty, empty] = 1
    p /= p.sum(1)[:, None]
    check(np.allclose(p.sum(1), 1.0))
    return p


def equilibrium(p, b, t):
    """Stationary solution of x' = b - x + t(P-I)x."""
    n = len(p)
    check(np.isfinite(t) and t >= 0 and p.shape == (n, n) and len(b) == n)
    check((p >= 0).all() and np.allclose(p.sum(1), 1) and np.isfinite(b).all())
    x = np.linalg.solve((1 + t) * np.eye(n) - t * p, b)
    check(np.max(np.abs(x - b - t * (p @ x - x))) < 1e-9 * max(float(np.max(abs(b))), 1))
    bound = max(float(np.max(abs(b))), 1) * 1e-9
    check((x >= b.min(0) - bound).all() and (x <= b.max(0) + bound).all())
    return x

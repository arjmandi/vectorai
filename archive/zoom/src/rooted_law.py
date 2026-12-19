"""Conditionally exchangeable sets, positive coefficients, and expansion by derivative."""

from dataclasses import dataclass

import numpy as np

from .rooted_features import FLAGS, PAIRS

MAX = 4
ORDER = FLAGS.sum(1).astype(int)
ALL = np.arange(8)
ALPHA = 0.5
CUTS = (3, 8, 16, 32)
TAIL = CUTS[-1] - 3
TEMPS = (0.65, 0.85, 1.0, 1.25, 1.6, 2.0)
BLEND = (0.25, 0.5, 0.75, 1.0, 1.25)


def weights(s, temp):
    if (
        s.ndim < 2
        or not np.isfinite(s).all()
        or np.max(np.abs(s)) > 32
        or not np.isfinite(temp)
        or temp < 0.5
    ):
        raise ValueError("Check log weights")
    s = np.asarray(s, float)
    return np.exp((s - s.max(-1, keepdims=True)) / temp)


def elementary(w, degree=MAX):
    """Positive prefix recursion along the last axis. All degrees, empty set included."""
    if w.ndim < 1 or w.shape[-1] == 0 or not 0 <= degree <= MAX:
        raise ValueError("Check polynomial shape")
    e = np.zeros((*w.shape[:-1], degree + 1))
    e[..., 0] = 1.0
    v = w.astype(float, copy=False)
    for t in range(1, degree + 1):
        if not v.shape[-1]:
            break
        e[..., t] = v.sum(-1)
        if t != degree:
            v = w[..., t:] * np.cumsum(v[..., :-1], axis=-1)
    return e


def left(w):
    """Polynomials to degree three before each address, excluding the address itself."""
    powers = [np.ones_like(w, dtype=float)]
    for _ in range(3):
        v = np.zeros_like(w, dtype=float)
        np.cumsum((powers[-1] * w)[..., :-1], axis=-1, out=v[..., 1:])
        powers.append(v)
    return powers


def contribution(w, p):
    """Credit each address its expected share without subtracting nearly equal products."""
    lefts = left(w)
    rights = [v[..., ::-1] for v in left(w[..., ::-1])]
    out = np.zeros_like(w, dtype=float)
    for a in range(4):
        for b in range(4 - a):
            out += p[..., a + b + 1, None] * lefts[a] * rights[b]
    return out * w


def prefixes(scores, temp):
    """P(M=m | k) from the starting 3+n weights, with k=0..4 including impossible cells."""
    if scores.ndim != 2 or scores.shape[1] < 7:
        raise ValueError("Expected three initial and at least four other candidates")
    a = weights(scores, temp)
    poly = elementary(a[:, 3:])
    prod = np.prod(np.where(FLAGS[None] > 0, a[:, None, :3], 1.0), axis=2)
    t = np.arange(5)[None, :] - ORDER[:, None]
    u = prod[:, :, None] * np.where(t[None] >= 0, poly[:, t.clip(min=0)], 0.0)
    prob = u / u.sum(1, keepdims=True)
    if not np.isfinite(prob).all() or np.any(prob[:, t >= 0] <= 0):
        raise ArithmeticError("Lost a feasible state")
    return prob


def likelihood(v, pick, temp):
    """Negative log likelihood of the unordered set at its observed size."""
    if v.ndim != 2 or pick.shape != v.shape or pick.dtype != bool or np.any(pick.sum(1) > MAX):
        raise ValueError("Expected a visible set")
    w = weights(v, temp)
    z = elementary(w)[np.arange(len(v)), pick.sum(1)]
    return np.log(z) - (np.log(w) * pick).sum(1)


def mix(start, tail, beta):
    if start.ndim != 2 or tail.ndim not in (2, 3) or beta < 0 or beta > 1.25:
        raise ValueError("Invalid mixing shape")
    root = start[:, 3:]
    expected = root.shape if tail.ndim == 2 else (len(root), 8, root.shape[1])
    if tail.shape != expected:
        raise ValueError("Different tail widths")
    raw = root if tail.ndim == 2 else root[:, None, :]
    return raw + beta * (tail - raw)


def take(x, order):
    """Read an ordered tail common across hypotheses or one per hypothesis."""
    if order.ndim == 2:
        order = order[:, None, :]
    return np.take_along_axis(x, order, axis=2)


def rank(s, r):
    return np.argsort(-s, axis=-1, kind="stable")[..., :r]


@dataclass
class Law:
    w: np.ndarray
    c: np.ndarray
    mass: np.ndarray
    first: np.ndarray
    point: np.ndarray
    given: np.ndarray

    def scores(self, order):
        return (elementary(take(self.w, order)) * self.c).sum(2), take(self.point, order).sum(2)

    def totals(self, order):
        x, y = self.scores(order)
        return x.sum(1), y.sum(1) + self.first

    def blind(self, r):
        """Integrate one new coordinate each step. Ties go to the earlier original rank."""
        n, m, d = self.w.shape
        if not 1 <= r <= d:
            raise ValueError("Impossible display")
        q = np.arange(n)
        pos = np.zeros((n, r), int)
        available = ALPHA * self.point.sum(1)
        poly = np.zeros((n, m, 5))
        poly[:, :, 0] = 1.0
        for j in range(r):
            coeff = (self.c[:, :, 1:] * poly[:, :, :-1]).sum(2)
            step = available + np.einsum("ni,nij->nj", coeff, self.w)
            win = step.argmax(1)
            pos[:, j] = win
            available[q, win] = -np.inf
            poly[:, :, 1:] += self.w[q, :, win, None] * poly[:, :, :-1]
        return pos

    def propose(self, logits, r):
        if logits.shape != self.w.shape or r < 1 or r > self.w.shape[2]:
            raise ValueError("Incompatible tail proposals")
        prior = self.mass
        plans = rank(logits, r)
        expected = np.einsum("ni,nij->nj", prior, logits)
        names = dict(
            blind=self.blind(r),
            fraction=rank(self.point.sum(1), r),
            mean=rank(expected, r),
            mode=plans[np.arange(len(plans)), prior.argmax(1)],
            first=plans[:, 1],
            none=plans[:, 0],
            every=plans[:, 7],
        )
        return names, plans


def posterior(scores, pi, logits, R, T):
    n = len(scores)
    if (
        scores.ndim != 2
        or logits.shape != (n, 8, scores.shape[1] - 3)
        or pi.shape != (n, len(PAIRS))
        or not np.isfinite(pi).all()
        or np.any(pi < 0)
        or not np.allclose(pi.sum(1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected a probability for each count pair and eight tail forecasts")
    mask = prefixes(scores, R)
    w = weights(logits, T)
    z = elementary(w)
    full = np.zeros_like(z)
    share = np.zeros_like(z)
    mass = np.zeros((n, 8))
    first = np.zeros(n)
    complete = np.zeros(n)
    covered = np.zeros(n)
    for col, (h, k) in enumerate(PAIRS):
        good = ALL[ORDER <= k]
        t = k - ORDER[good]
        prob = mask[:, good, k] * pi[:, col, None]
        mass[:, good] += prob
        share[:, good, t] += prob / h
        first += (prob * ORDER[good]).sum(1) / h
        covered += pi[:, col] * k / h
        if h == k:
            full[:, good, t] += prob
            complete += pi[:, col]
    c = full / z
    point = contribution(w, share / z)
    given = rank(w, w.shape[-1])
    val = Law(w, c, mass, first, point, given)
    total = val.totals(given)
    if (
        not np.isfinite(point).all()
        or np.any(point < 0)
        or max(np.max(np.abs(p - q)) for p, q in zip(total, (complete, covered), strict=True))
        > 1e-10
        or np.max(np.abs(mass.sum(1) - 1)) > 1e-10
    ):
        raise ArithmeticError("Invalid posterior normalization")
    return val

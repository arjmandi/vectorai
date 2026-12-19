"""A common law for short addresses and long passages, plus matched direct rules."""

from dataclasses import dataclass

import numpy as np

from .chervil import FAMILIES, original_spans
from .guten import check

EPS = 1.0e-7
NULL, NO, YES = -1, -2, -3
EPS_LOG = 1.0e-8
ORDERS = FAMILIES + ("average",)
RULES = ("score", "independent", "product", "one", "half", "strong", "joint")
DIRECT = ("top", "bm25_fit", "context", "transfer")
RAW = tuple(f"{k}_{n}" for n in (1, 4, 8, 16) for k in ("raw", "margin", "rawprior", "marginprior"))
METHODS = DIRECT + RAW + tuple(f"{m}_{rule}" for m in ORDERS for rule in RULES)
PRIMARY = "field_half"
NONE = -1.0e6


def unit_mass(scores):
    odds = np.clip(scores, EPS, 1 - EPS)
    x = np.r_[odds / (1 - odds), 1.0]
    return x / x.sum()


def geometry(e):
    keep = {}
    for t in e.unit:
        keep.setdefault(t, len(keep))
    indexes = np.array([keep[t] for t in e.unit], "i")
    ids = np.array(
        [j for j, t in enumerate(e.unit) if j == 0 or indexes[j] > indexes[:j].max()], "i"
    )
    n, m = len(e.src), len(keep)
    check(len(ids) == m)
    k = np.ones((n + 1, m + 3))
    if m:
        lo = np.array([t[0][0] for t in keep])
        hi = np.array([t[-1][1] for t in keep])
        k[:n, :m] = (e.src[:, 1, None] <= lo) & (e.src[:, 2, None] >= hi)
        k[n, :m] = 0.05
        check((k[:n, :m].sum(0) > 0).all())
    return indexes, np.r_[ids, NO, YES, NULL], k


def equations(p, q, k, u, v, c):
    return -c * np.log(k @ (q * np.exp(v))), -c * np.log(k.T @ (p * np.exp(u)))


def solution(p, q, k, c, tol=EPS_LOG):
    """Alternating steps. The returned bound uses the simultaneous fixed-point residual."""
    check(0 < c < 1 and k.shape == (len(p), len(q)) and len(p) > 0 and len(q) > 0)
    check(
        np.min(k) >= 0
        and np.min(p) > 0
        and np.min(q) > 0
        and (k.sum(0) > 0).all()
        and (k.sum(1) > 0).all()
    )
    v = np.zeros_like(q)
    for it in range(1, 151):
        u = -c * np.log(k @ (q * np.exp(v)))
        w = -c * np.log(k.T @ (p * np.exp(u)))
        if np.max(np.abs(w - v)) <= tol * (1 - c):
            a, b = equations(p, q, k, u, w, c)
            error = max(np.max(np.abs(a - u)), np.max(np.abs(b - w))) / (1 - c)
            if error <= tol:
                return u, w, it, float(error)
        v = w
    raise ArithmeticError("Marginal solver did not converge")


def mixture(p, q, k, u, v):
    a = p * np.exp(u)
    b = q * np.exp(v)
    m = a[:, None] * k * b
    z = m.sum()
    check(z > 0 and np.isfinite(z))
    return m / z


def probabilities(e, mode):
    if mode == "average":
        return e.pc.mean(1, dtype="d"), e.ps.mean(1, dtype="d")
    i = FAMILIES.index(mode)
    return e.pc[:, i].astype("d"), e.ps[:, i].astype("d")


@dataclass
class Law:
    index: np.ndarray
    children: np.ndarray
    k: np.ndarray
    primary: np.ndarray
    secondary: np.ndarray
    p: np.ndarray
    q: np.ndarray

    @classmethod
    def make(cls, e, mode, structure=None, include=0):
        index, children, k = structure if structure is not None else geometry(e)
        pc, ps = probabilities(e, mode)
        direct = pc[:, 0]
        qs = np.zeros(len(children) - 1)
        if len(index):
            np.maximum.at(qs, index, ps[:, include])
        qs[-2] = min(1.0, pc[:, 3].sum())
        qs[-1] = min(1.0, pc[:, 2].sum())
        return cls(index, children, k, direct, qs, unit_mass(direct), unit_mass(qs))

    def measures(self, mode):
        if mode == "independent":
            return self.p[:, None] * self.q, 0, 0.0
        if mode in ("product", "joint"):
            u, v = np.zeros_like(self.p), np.zeros_like(self.q)
            it = 0
            err = 0.0
        elif mode == "one":
            u, v = equations(
                self.p, self.q, self.k, np.zeros_like(self.p), np.zeros_like(self.q), 0.5
            )
            it = 1
            err = 0.0
        else:
            check(mode in ("half", "strong"))
            u, v, it, err = solution(self.p, self.q, self.k, 0.5 if mode == "half" else 0.8)
        return mixture(self.p, self.q, self.k, u, v), it, err


def direct(e):
    n = len(e.src)
    if n == 0:
        for name in DIRECT + RAW:
            yield name, NULL, NULL, NONE, NONE
        return
    for j, key in enumerate(DIRECT):
        if j == 0:
            z = np.array([e.cs[c, 2] for c in e.src[:, 0]])
        else:
            z = e.prob[:, j - 1]
        i = int(z.argmax())
        available = np.flatnonzero(e.primary & (e.father == i))
        w = int(available[0]) if len(available) else NULL
        yield key, i, w, float(z[i]), float(e.raw[w, 1]) if w >= 0 else NONE
    for depth in (1, 4, 8, 16):
        for adjusted in (False, True):
            for column, name in enumerate(("raw", "margin")):
                tag = name + ("prior" if adjusted else "") + f"_{depth}"
                allowed = np.flatnonzero(e.primary & (e.father < depth))
                if not len(allowed):
                    yield tag, NULL, NULL, NONE, NONE
                    continue
                v = e.raw[allowed, column]
                if adjusted:
                    v = v + np.log(np.clip(e.prob[e.father[allowed], 1].astype(float), EPS, 1.0))
                wp = int(np.argmax(v))
                w = int(allowed[wp])
                yield tag, int(e.father[w]), w, float(v[wp]), float(v[wp])


def decide(e):
    names = []
    choices = []
    scores = []
    diag = []
    for name, i, j, x, y in direct(e):
        names.append(name)
        choices.append((i, j))
        scores.append((x, y))
    shape = geometry(e)
    for model in ORDERS:
        problem = Law.make(e, model, shape)
        for rule in RULES:
            names.append(f"{model}_{rule}")
            if not len(e.src):
                choices.append((NULL, NULL))
                scores.append((NONE, NONE))
                continue
            if rule == "score":
                left = problem.primary
                right = problem.secondary
            else:
                g, it, err = problem.measures(rule)
                left = g.sum(1)[:-1]
                right = g.sum(0)[:-1]
                if model == "field" and rule in ("half", "strong"):
                    diag.extend((it, err))
                if rule == "joint":
                    # Highest joint pair among supported nonempty answers.
                    u, v = np.unravel_index(g[:-1, :-1].argmax(), (g.shape[0] - 1, g.shape[1] - 1))
                    choices.append((int(u), int(problem.children[v])))
                    scores.append((float(left[u]), float(right[v])))
                    continue
            u = int(left.argmax())
            v = int(right.argmax())
            choices.append((u, int(problem.children[v])))
            scores.append((float(left[u]), float(right[v])))
    check(tuple(names) == METHODS and np.isfinite(scores).all())
    return (
        np.asarray(choices, "i"),
        np.asarray(scores, "d"),
        np.array(diag if diag else [0] * 4, dtype="d"),
    )


def addresses(e, indices):
    long = [tuple(int(t) for t in e.cs[j, :2]) for j in e.src[:, 0]]
    short = [original_spans(e.ids, t) for t in e.unit]
    verdict = {NULL: None, NO: 0, YES: 1}
    return [(None if i == NULL else long[i], verdict[j] if j < 0 else short[j]) for i, j in indices]


def threshold(scores, correct, eligible, proposed):
    """Max exact micro F1. A score equality group can never be split."""
    eligible = int(eligible)
    good = np.flatnonzero(proposed)
    if not len(good) or not eligible:
        return 1.0e6
    order = good[np.argsort(-scores[good], kind="stable")]
    counts = np.cumsum(correct[order], dtype=np.int64)
    if not counts[-1]:
        return 1.0e6
    last = np.flatnonzero(np.r_[scores[order[1:]] != scores[order[:-1]], True])
    at = last[np.argmax(counts[last] / (eligible + 1 + last))]
    return float(scores[order[at]])

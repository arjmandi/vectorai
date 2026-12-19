"""Train the global vocabulary and the correction in a query-weighted coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from .bearings import blocks, boundaries
from .compass import Shared, lexical, unit


def synthesize(counts, sums, inputs, gram):
    """One type vote per observed word in the affine prior, one pseudo-observation afterward."""
    known = counts > 0
    d = inputs.shape[1]
    if (
        counts.shape != (len(inputs),)
        or sums.shape != inputs.shape
        or gram.shape != (d, d)
        or counts.min() < 0
        or not known.any()
        or not np.isfinite(gram).all()
    ):
        raise ValueError("Invalid training statistics")
    x = unit(inputs)
    observed = sums[known] / counts[known, None]
    center = x[known].mean(axis=0)
    target = observed.mean(axis=0)
    a = x[known] - center
    reg = solve(a.T @ a + np.eye(d), a.T @ (observed - target), assume_a="pos")
    table = unit((x - center) @ reg + target + sums)
    w, p = np.linalg.eigh((gram + gram.T) * 0.5)
    p = p[:, ::-1]
    p *= np.sign(p[np.argmax(abs(p), axis=0), np.arange(d)])
    scale = np.sqrt(np.clip(w[::-1], 1.0e-8, None))
    return Shared(table.astype("<f2"), (p / scale).astype("<f4"), (p * scale).astype("<f4"))


def learn(inputs, streams):
    counts = np.zeros(len(inputs), dtype=np.int64)
    sums = np.zeros(inputs.shape, dtype=np.float64)
    gram = None
    for j, (ids, values) in enumerate(streams):
        if len(values) != len(ids) or ids.min() < 0 or ids.max() >= len(inputs):
            raise ValueError("Check calibration projections")
        for a in range(0, len(ids), 2048):
            part = slice(a, a + 2048)
            x = unit(values[part])
            counts += np.bincount(ids[part], minlength=len(counts))
            np.add.at(sums, ids[part], x)
            if j == 0:
                if gram is None:
                    gram = np.zeros((values.shape[1], values.shape[1]))
                gram += (x.T @ x) / len(ids)
    if gram is None:
        raise ValueError("No calibration inputs")
    return synthesize(counts, sums, inputs, gram), counts


@dataclass(frozen=True)
class Stats:
    center: np.ndarray
    var: np.ndarray


def moments(values, ptr, lookup=None, chunk=8192):
    ptr = boundaries(ptr, len(values))
    d = values.shape[1] if lookup is None else lookup.shape[1]
    mean = np.empty((len(ptr) - 1, d))
    var = np.empty(len(mean))
    for ids, span, inside in blocks(ptr, chunk):
        x = unit(values[span]) if lookup is None else lookup[values[span]].astype(float)
        lens = np.diff(inside)
        mean[ids] = np.add.reduceat(x, inside[:-1], axis=0) / lens[:, None]
        length = np.einsum("ij,ij->i", x, x)
        v = np.add.reduceat(length, inside[:-1]) / lens - np.sum(mean[ids] ** 2, axis=1)
        var[ids] = np.maximum(v, 0.0)
    return Stats(mean, var)


def angular(source, word):
    a = source.var
    b = word.var
    return np.clip(np.divide(a, b, out=np.ones_like(a), where=b > 1.0e-12), 0.0, 2.0)


def full(values, ptr, directions, chunk=8192, batch=96):
    """Evaluate every position in float64 without copying a whole book to that precision."""
    ptr = boundaries(ptr, len(values))
    if batch < 1 or chunk < 1:
        raise ValueError("Invalid block sizes")
    u = unit(directions)
    factor = np.sqrt(u.shape[1]) / 2
    out = np.empty((len(u), len(ptr) - 1), float)
    for ids, span, cuts in blocks(ptr, chunk):
        x = unit(values[span])
        n = np.diff(cuts)
        for start in range(0, len(u), batch):
            sl = slice(start, start + batch)
            a = u[sl] @ x.T
            a *= factor
            np.exp(a, out=a)
            b = np.add.reduceat(a, cuts[:-1], axis=1) / n
            out[sl, ids] = np.log(b) / factor
    return out


def proxies(table, ids, ptr, directions, block=16):
    ptr = boundaries(ptr, len(ids))
    code, inv = np.unique(ids, return_inverse=True)
    words = table[code].astype(float)
    q = unit(directions)
    out = {m: np.empty((len(q), len(ptr) - 1)) for m in ("mean", "max", "tilt")}
    for start in range(0, len(q), block):
        part = slice(start, start + block)
        for mode, arr in out.items():
            arr[part] = lexical(q[part], words, inv, ptr, mode)
    return out


@dataclass(frozen=True)
class Weights:
    coef: np.ndarray
    bias: np.ndarray
    lam: np.ndarray

    def write(self, plan, mode, bits):
        return plan.write(mode, bits, self.coef, self.bias, self.lam)

    def score(self, coords, lex=None):
        out = coords[:, : self.coef.shape[1]] @ self.coef.T + self.bias
        if lex is not None:
            out += lex * self.lam
        return out


def slope(dual, r, source, word=None, match=False):
    if not 0 < r <= dual.shape[1]:
        raise ValueError("Invalid slope width")
    center = source.center
    zero = np.zeros(len(center))
    if word is None:
        if match:
            raise ValueError("Need a lexical variance")
        return Weights(center @ dual[:, :r], zero, zero)
    lam = angular(source, word) if match else np.ones(len(center))
    return Weights((center - lam[:, None] * word.center) @ dual[:, :r], zero, lam)


class Ridge:
    def __init__(self, x, y, r, rho):
        if not 0 < r <= x.shape[1] or rho <= 0 or len(x) != len(y) or not len(x):
            raise ValueError("Invalid regression settings")
        self.z = np.column_stack((x[:, :r], np.ones(len(x))))
        self.left = solve(
            self.z.T @ self.z + len(x) * rho * np.eye(r + 1), self.z.T, assume_a="pos"
        )
        self.y = y
        self.base = self.left @ y

    def direct(self):
        return Weights(self.base[:-1].T, self.base[-1], np.zeros(self.base.shape[1]))

    def corrections(self, proxy, eta=1.0e-5):
        if proxy.shape != self.y.shape or eta <= 0:
            raise ValueError("Check response panel")
        adjustment = self.left @ proxy
        exact = self.base - adjustment
        fixed = Weights(exact[:-1].T, exact[-1], np.ones(self.base.shape[1]))
        match = self.z.T @ proxy

        def dot(a, b):
            return np.einsum("ij,ij->j", a, b)

        num = dot(proxy, self.y) - dot(match, self.base)
        den = dot(proxy, proxy) - dot(match, adjustment)
        if den.min() < -1.0e-9:
            raise ArithmeticError("Negative Schur complement")
        prior = eta * len(proxy)
        lam = np.clip((num + prior) / (np.maximum(den, 0) + prior), 0, 2)
        new = self.base - lam * adjustment
        return fixed, Weights(new[:-1].T, new[-1], lam)


def top8(x):
    """Partial selection with a stable full sort for ties on the edge."""
    if x.ndim != 2 or x.shape[1] < 8 or not np.isfinite(x).all():
        raise ValueError("Invalid scores for an eight-address display")
    idx = np.argpartition(-x, 7, axis=1)[:, :8].copy()
    low = np.take_along_axis(x, idx, axis=1).min(axis=1)
    ambiguous = np.count_nonzero(x == low[:, None], axis=1) > 1
    if np.any(ambiguous):
        idx[ambiguous] = np.argsort(-x[ambiguous], axis=1, kind="stable")[:, :8]
    return np.sort(idx, axis=1)


@dataclass(frozen=True)
class Comparison:
    energy: np.ndarray
    loss: np.ndarray
    overlap: np.ndarray

    def summary(self):
        error = float(np.sqrt(self.loss.sum() / self.energy.sum()))
        same = float(self.overlap.mean())
        return dict(error=error, overlap=same, selection=error + 0.5 * (1.0 - same))


class Target:
    def __init__(self, scores):
        self.center = scores - scores.mean(axis=1, keepdims=True)
        self.energy = np.einsum("ij,ij->i", self.center, self.center)
        if self.energy.sum() <= 0:
            raise ValueError("No teacher contrast")
        self.idx = top8(scores)

    def compare(self, scores):
        if self.center.shape != scores.shape:
            raise ValueError("Different score coordinates")
        pred = top8(scores)
        overlap = (pred[:, :, None] == self.idx[:, None, :]).any(axis=2).mean(axis=1)
        delta = scores - scores.mean(axis=1, keepdims=True) - self.center
        return Comparison(self.energy, np.einsum("ij,ij->i", delta, delta), overlap)

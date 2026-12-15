import csv
import re
import string
from collections import Counter

import numpy as np

from src.data import CACHE, RESULTS, squad
from src.read import END, START

from .candidates import get, sample

DROP = str.maketrans("", "", string.punctuation)
ART = re.compile(r"\b(a|an|the)\b")


def tokens(s):
    return ART.sub(" ", s.lower().translate(DROP)).split()


def score(pred, refs):
    p = tokens(pred)
    a = Counter(p)
    em, f1 = 0, 0.0
    for ref in refs:
        t = tokens(ref)
        em = max(em, int(p == t))
        if p and t:
            f1 = max(f1, 2 * sum((a & Counter(t)).values()) / (len(p) + len(t)))
    return em, f1


def write(name, rows):
    with (RESULTS / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(x, group, n=4000, seed=315):
    inv = np.unique(group, return_inverse=True)[1]
    sums = np.bincount(inv, weights=x)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    # Keep question-level resampling below the memory of the trained models.
    # Batching by full rows preserves the random draws of the original estimator.
    z = np.empty(n)
    block = max(1, 1_000_000 // len(counts))
    for start in range(0, n, block):
        size = min(block, n - start)
        trials = rng.integers(len(counts), size=(size, len(counts)))
        z[start : start + size] = sums[trials].sum(axis=1) / counts[trials].sum(axis=1)
    return [float(v) for v in [np.mean(x), *np.quantile(z, [0.025, 0.975])]]


class Trial:
    def __init__(self, split, n=0, model="reader", rank="prior", k=8, ids=None, rows=None):
        d = squad(split)
        self.split, self.model, self.data = split, model, d
        self.rows = ix = sample(d, n) if rows is None else rows
        self.cluster = d.cluster[ix]
        z = np.load(CACHE / f"{split}-rank.npz")
        self.p = z["b"][ix, :k]
        self.ids = ids = z[rank][ix, :k] if ids is None else ids
        self.o = get(split, model, ix, ids)
        self.hit = (ids == d.labels[ix, None]).astype(float)
        self.em = np.zeros(ids.shape)
        self.f1 = np.zeros(ids.shape)
        for i, j in np.ndindex(ids.shape):
            s, e = self.o[i, j, [START, END]].astype(int)
            pred = d.docs[ids[i, j]][s:e]
            self.em[i, j], self.f1[i, j] = score(pred, d.refs[ix[i]])
        self.support = self.f1 * self.hit
        self.i = np.arange(len(ix))

    def measure(self, winner, depth):
        out = [self.em, self.f1, self.hit, self.support]
        return dict(
            n=len(self.i),
            reads=float(np.mean(depth)),
            **{
                name: float(a[self.i, winner].mean())
                for name, a in zip(["em", "f1", "hit", "grounded"], out, strict=True)
            },
        )


def hull(x, y, budget):
    """Best query-independent random mixture of any pair of operating points."""
    solutions = [(v, i, i, 1.0) for i, (u, v) in enumerate(zip(x, y, strict=True)) if u <= budget]
    for i, a in enumerate(x):
        for j, b in enumerate(x):
            if a < budget < b:
                p = (b - budget) / (b - a)
                solutions.append((p * y[i] + (1 - p) * y[j], i, j, p))
    return max(solutions)

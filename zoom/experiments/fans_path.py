"""A geometry audit of actual maxima, sharp one-direction bounds and the split field."""

import sys

import numpy as np

from src.fans import WIDTHS, bounds, length, tree
from src.gauge import K, unit
from src.vertex_data import N, load, titles
from src.vertex_study import verify

from .fans_train import prepare, ready, save

TOL = 2.0e-8
CLOCK = (0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95, 0.99, 1.0)
GRIDS = (1, 2, *WIDTHS, N)


def levels(t):
    nodes = []
    where = {}
    depth = {}
    edges = []
    cuts = []
    for n in range(1, N + 1):
        ids = t.split(n)
        parts = [tuple(np.flatnonzero(ids == j)) for j in range(n)]
        new = [part for part in parts if part not in where]
        if n == 1:
            depth[new[0]] = 0
        else:
            if len(new) != 2:
                raise ArithmeticError("Not a binary tree")
            parent = tuple(sorted(new[0] + new[1]))
            edges.append((depth[parent] + 1, where[parent], len(nodes), len(nodes) + 1))
            for child in new:
                depth[child] = depth[parent] + 1
        for part in new:
            where[part] = len(nodes)
            nodes.append(part)
        cuts.append([where[part] for part in parts])
    if len(nodes) != 2 * N - 1:
        raise ArithmeticError("Incomplete tree")
    return nodes, cuts, edges


class Cloud:
    def __init__(self, index):
        size = index.groups
        order = np.argsort(index.g, kind="stable")
        self.v = index.v[order]
        self.p = np.r_[0, np.bincount(index.g, minlength=size).cumsum()]
        self.present = self.p[1:] > self.p[:-1]
        self.words = index.table.astype(float)
        self.marker = (
            np.zeros((size, self.words.shape[1]))
            if index.extra is None
            else index.extra.astype(float)
        )
        self.radius = self.combine(length(self.words)[None, :], length(self.marker)[None, :])[0]

    def combine(self, x, z):
        scores = np.maximum(z, 0.0)
        j = self.present
        if j.any():
            r = np.maximum.reduceat(x[:, self.v], self.p[:-1][j], axis=1)
            scores[:, j] = np.maximum(scores[:, j], r)
        return scores

    def support(self, u):
        return np.vstack(
            [
                self.combine(x @ self.words.T, x @ self.marker.T)
                for x in np.array_split(u, 1 + (len(u) - 1) // 8)
            ]
        )


def compare(y, full, idx):
    first = np.argsort(-y, kind="stable")[:K]
    delta = y - full
    return dict(
        bias=delta.mean(),
        mae=np.abs(delta).mean(),
        centered=delta.std(),
        maximum=np.abs(delta).max(),
        overlap=np.isin(first, idx).mean(),
        order=int(np.array_equal(first, idx)),
    )


def diagnose(x, book, cloud):
    t = tree(x)
    q = x.astype(float)
    nodes, cuts, edges = levels(t)
    u = np.stack([q[list(ids)].sum(0) for ids in nodes])
    h = cloud.support(u)
    shift = book.affine(x)
    full = h[cuts[-1]].mean(axis=0) + shift
    first = np.argsort(-full, kind="stable")[:K]
    depth = np.array([v[0] for v in edges])
    dividend = np.stack([(h[a] + h[b] - h[c]) / N for _, c, a, b in edges])
    if np.min(dividend) < -TOL:
        raise ArithmeticError("Negative split")
    root = h[0] / N + shift
    if np.max(np.abs(root + dividend.sum(axis=0) - full)) > TOL:
        raise ArithmeticError("Missing corrections")
    previous = np.zeros(len(first), bool)
    paths = []
    for fee in CLOCK:
        w = fee**depth
        y = root + w @ dividend
        derivative = (depth * fee ** (depth - 1)) @ dividend
        ids = np.argsort(-y, kind="stable")[:K]
        matches = np.isin(first, ids)
        paths.append(
            dict(
                time=fee,
                expected=1 + w.sum(),
                rate=derivative.mean(),
                lost=int(np.sum(previous & ~matches)),
                found=int(np.sum(~previous & matches)),
                **compare(y, full, first),
            )
        )
        previous = matches
    stats = []
    previous = np.zeros(len(first), bool)
    for k in GRIDS:
        cols = cuts[k - 1]
        v = h[cols]
        lo, hi = bounds(q, t.split(k), v, cloud.radius)
        lo += shift
        hi += shift
        under = float(np.min(full - lo))
        over = float(np.min(hi - full))
        if min(under, over) < -TOL:
            raise ArithmeticError("A score escaped its interval")
        threshold = float(np.partition(lo, -K)[-K])
        safe = hi >= threshold - TOL
        if not safe[first].all():
            raise ArithmeticError("A direct compact winner was excluded")
        delta = (length(q).sum() - length(u[cols]).sum()) / N
        ids = np.argsort(-lo, kind="stable")[:K]
        matches = np.isin(first, ids)
        metrics = dict(
            width=k,
            delta=delta,
            negative_lower=min(0.0, under),
            negative_upper=min(0.0, over),
            interval=(hi - lo).mean(),
            candidates=int(safe.sum()),
            skipped=int(len(hi) - safe.sum()),
            losses=int(np.sum(previous & ~matches)),
            **compare(lo, full, first),
        )
        previous = matches
        adjusted = compare(lo + delta * book.radius, full, first)
        stats.append(dict(**metrics, **{"r_" + k: v for k, v in adjusted.items()}))
    return stats, paths


def main():
    verify("FANS-GRADE.sha256")
    verify("FANS-REPLIES.sha256")
    shared, calibration = ready("test")
    grids = []
    paths = []
    for b in titles("test"):
        book, record, _ = prepare("test", b, shared, calibration)
        q = unit(load(b, "ask")[:5])
        cloud = Cloud(record.index)
        for i, x in enumerate(q):
            a, c = diagnose(x, book, cloud)
            meta = dict(book=b, query=i, groups=book.groups, tolerance=TOL)
            grids.extend([dict(**meta, **r) for r in a])
            paths.extend([dict(**meta, **r) for r in c])
        print(b, len(grids), len(paths), flush=True)
    save("test_bounds", grids)
    save("test_curve", paths)


if __name__ == "__main__":
    if sys.argv[1:] != ["test"]:
        raise ValueError("Check geometry sample")
    main()

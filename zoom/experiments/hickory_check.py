"""Verify the layered design by exhaustive enumeration on small graphs only."""

from itertools import product

import numpy as np
from scipy.linalg import qr

from src.hickory import Design, Law, count

from .common import write


class Enumeration:
    def __init__(self, links):
        size = [links[0].shape[0], *(g.shape[1] for g in links)]
        self.shape = size
        self.paths = np.array(
            [
                p
                for p in product(*(range(v) for v in size))
                if all(a[p[j], p[j + 1]] for j, a in enumerate(links))
            ]
        )
        if len(self.paths) != count(links) or not len(self.paths):
            raise ArithmeticError("Wrong path count")
        self.z = np.hstack([np.eye(v)[self.paths[:, j]] for j, v in enumerate(size)])
        self.rank = int(np.linalg.matrix_rank(self.z))
        cols = qr(self.z, mode="economic", pivoting=True)[2][: self.rank]
        self.x = self.z[:, cols]

    def project(self, w):
        rows = []
        for i in range(self.paths.shape[1] - 1):
            # Inactive vertices can have larger indices than the last active one.
            g = np.zeros(self.shape[i : i + 2])
            np.add.at(g, (self.paths[:, i], self.paths[:, i + 1]), w)
            rows.append(g)
        return Law(rows)

    def probability(self, law):
        p = law.marginal[0][self.paths[:, 0]].copy()
        for i, t in enumerate(law.forward):
            p *= t[self.paths[:, i], self.paths[:, i + 1]]
        return p

    def full(self, p):
        moment = (self.x.T * p) @ self.x
        y = np.linalg.solve(moment, self.x.T).T
        sign, volume = np.linalg.slogdet(moment)
        if sign <= 0:
            raise ArithmeticError("Degenerate design")
        return np.sum(self.x * y, axis=1), volume

    def steps(self, steps):
        return sum(t[self.paths[:, i], self.paths[:, i + 1]] for i, t in enumerate(steps))


def graph(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    size = rng.integers(1, 5, size=n)
    links = [
        rng.random((a, b)) < (0.18 + 0.12 * (seed % 5))
        for a, b in zip(size, size[1:], strict=False)
    ]
    for g in links:
        g[0, 0] = True
    return links


def discrepancy(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def audit(links, seed, iterations=4):
    rng = np.random.default_rng(seed + 29401)
    graph = Enumeration(links)
    k = len(graph.paths)
    arbitrary = rng.uniform(0.1, 1.2, k) ** 2
    arbitrary /= arbitrary.sum()
    _, raw = graph.full(arbitrary)
    first = graph.project(arbitrary)
    uniform = Law.create(links)
    p = graph.probability(first)
    _, done = graph.full(p)
    record = dict(
        seed=seed,
        levels=len(links) + 1,
        vertices=graph.z.shape[1],
        paths=k,
        rank=graph.rank,
        det_gain=done - raw,
        uniform=discrepancy(graph.probability(uniform), 1.0 / k),
    )
    bias = [rng.normal(size=len(m)) * 0.45 for m in first.marginal]
    exact = np.exp(graph.z @ np.concatenate(bias))
    record["gibbs"] = discrepancy(graph.probability(Law.create(links, bias)), exact / exact.sum())
    score = [rng.normal(size=len(m)) for m in first.marginal]
    val = graph.z @ np.concatenate(score)
    design = Design.on(first)
    base = None
    for step, law, info in design.trace(first, iterations):
        p = graph.probability(law)
        ell, ld = graph.full(p)
        if info.rank != graph.rank:
            raise ArithmeticError("Wrong rank")
        if step == 0:
            base = ld - info.logdet
        grad = np.concatenate(law.gradient(score))
        h = 1e-5
        a = p * np.exp(h * val)
        b = p * np.exp(-h * val)
        num = (a / a.sum() - b / b.sum()) @ graph.z / (2 * h)
        target = graph.z.T @ (p * (val - p @ val))
        update = info.update(law)
        changed = graph.project(p * ell / graph.rank)
        # Single multiplicative step is Euler on the path probabilities.
        # Its two-level marginals must agree with the compressed update.
        vel = p * (ell / graph.rank - 1.0)
        tangent = 0.0
        for i, (g, new) in enumerate(zip(law.pair, update.pair, strict=True)):
            x, y = graph.paths[:, i], graph.paths[:, i + 1]
            tangent += (new[x, y] - g[x, y]) / g[x, y]
            if i:
                m = law.marginal[i]
                tangent -= (update.marginal[i][x] - m[x]) / m[x]
        tests = dict(
            logdet=abs((ld - info.logdet) - base),
            mean=discrepancy(info.mean, graph.rank),
            score=discrepancy(graph.steps(info.steps), ell),
            peak=discrepancy(info.peak, ell.max()),
            gradient=discrepancy(grad, target),
            finite=discrepancy(grad, num),
            derivative=discrepancy(tangent * p, vel),
            update=max(discrepancy(u, v) for u, v in zip(update.pair, changed.pair, strict=True)),
        )
        for key, value in tests.items():
            record[key] = max(record.get(key, 0.0), float(value))
    if (
        not all(np.isfinite(v) for v in record.values())
        or done < raw - 1e-7
        or max(record[k] for k in ("uniform", "gibbs", *tests)) > 1.0e-7
    ):
        raise ArithmeticError(record)
    return record


def run():
    rows = [audit(graph(i), i) for i in range(512)]
    write("hickory_check", rows)
    print("graphs", len(rows), "paths", sum(x["paths"] for x in rows))
    print("gain", min(x["det_gain"] for x in rows), max(x["det_gain"] for x in rows))
    print({k: max(x[k] for x in rows) for k in list(rows[0])[6:]})


if __name__ == "__main__":
    run()

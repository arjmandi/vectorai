"""Incremental separation for two-stage width selection. Solver output needs validation."""

import numpy as np
from scipy.sparse import csr_matrix

from .rowan import check
from .teak import FACTOR, certificate, violate


def transpose(path, n):
    return tuple((np.asarray(path)[:, None] > np.arange(n)[None, :]).sum(0).tolist())


class Engine:
    """Incremental LP. The only required optimizer interface is to propose multipliers."""

    def __init__(self, c):
        from highspy import Highs, HighsStatus

        self.c = c
        self.n = len(c.boxes)
        h = self.h = Highs()
        self.ok = HighsStatus.kOk
        self.inf = h.getInfinity()
        for k, v in (
            ("output_flag", False),
            ("threads", 1),
            ("presolve", "off"),
            ("solver", "simplex"),
            ("simplex_strategy", 1),
        ):
            check(h.setOptionValue(k, v) == self.ok)
        self.offset, self.scale, cent = c.units
        nx = self.n
        check(
            h.addCols(nx, cent.astype(float), np.zeros(nx), np.full(nx, self.inf), 0, [], [], [])
            == self.ok
        )
        check(
            h.addRow(c.groups, c.groups, nx, np.arange(nx, dtype=np.int32), np.ones(nx)) == self.ok
        )
        self.masks = []
        self.need = []
        self.keys = []
        self.seen = {}
        self.plus(c.seed())
        self.rounds = 0

    def plus(self, items):
        batch = {}
        for path in items:
            mask, d = self.c.cut(path)
            label = np.packbits(mask).tobytes()
            if d > self.seen.get(label, 0):
                batch[label] = (mask, d, path)
                self.seen[label] = d
        if not batch:
            return 0
        masks, needs, keys = zip(*batch.values(), strict=True)
        a = csr_matrix(np.asarray(masks, float))
        b = np.asarray(needs, dtype=float)
        check(
            self.h.addRows(len(b), b, np.full(len(b), self.inf), a.nnz, a.indptr, a.indices, a.data)
            == self.ok
        )
        self.masks.extend(masks)
        self.need.extend(needs)
        self.keys.extend(keys)
        return len(b)

    def cut(self, x, more=48):
        d = self.c.demand
        s = self.c.to_board(x)
        violated = [key for gap, key in violate(d, s, self.c.b, more) if gap > 1.0e-7]
        if not violated:
            return 0
        violated.extend(
            transpose(key, len(d)) for gap, key in violate(d.T, s.T, self.c.b, more) if gap > 1.0e-7
        )
        count = self.plus(violated)
        check(count > 0)
        return count

    def step(self):
        from highspy import HighsModelStatus

        self.rounds += 1
        check(self.h.run() == self.ok)
        status = self.h.getModelStatus()
        if status == HighsModelStatus.kInfeasible:
            return None
        check(status == HighsModelStatus.kOptimal)
        sol = self.h.getSolution()
        return np.asarray(sol.col_value), np.asarray(sol.row_dual)[1:], self.h.getObjectiveValue()

    def certify(self, dual):
        bids = [
            (key, int(round(q * FACTOR)))
            for q, key in zip(dual, self.keys[: len(dual)], strict=True)
            if q > 1.0e-8
        ]
        lower, common = certificate(self.c, bids)
        return dict(lower=lower, common=common, bids=bids)

    def value(self, x):
        return self.c.groups * self.offset + self.scale * x

    def root(self, budget=128):
        r = None
        for _ in range(budget):
            x, dual, obj = self.step()
            n = self.cut(x)
            if not n:
                r = self.certify(dual)
                return dict(**r, x=x, lp=self.value(obj), rounds=self.rounds, rows=len(self.keys))
        return dict(
            **self.certify(dual), x=x, lp=self.value(obj), rounds=self.rounds, rows=len(self.keys)
        )


def round_counts(c, x):
    if np.max(np.abs(x - np.rint(x))) > 1.0e-5:
        return None
    return c.assign(np.rint(x).astype(np.int64))


def descend(e, budget=512, initial=None, policy=0, verbose=False):
    """Primal heuristic. Only charges checked on actual integer partitions are retained."""
    c = e.c
    winner = initial
    high = np.inf if initial is None else c.charge(initial)
    root = e.rounds
    lower = np.zeros(e.n, dtype=np.int64)
    upper = np.full(e.n, c.groups, dtype=np.int64)

    def visit(depth):
        nonlocal winner, high
        count = 0
        while e.rounds - root < budget:
            r = e.step()
            if r is None:
                return
            x, _, obj = r
            if round(e.value(obj)) >= high:
                return
            f = x - np.floor(x + 1.0e-7)
            score = np.minimum(f, 1 - f)
            integer = score.max() < 1.0e-7
            if not integer and count >= (3 if depth < 12 else 1):
                break
            if integer:
                order = round_counts(c, x)
                if order is not None:
                    price = c.charge(order)
                    if price < high:
                        winner = order
                        high = price
                        if verbose:
                            print("update", e.rounds - root, depth, price, len(e.keys), flush=True)
                    return
            if not e.cut(x):
                break
            count += 1
        else:
            return
        check(not integer)
        if policy == 1:
            j = int(np.argmax(score * c.boxes[:, 1]))
        elif policy == 2:
            j = int(np.argmax(score * c.boxes[:, 0]))
        elif policy == 3:
            j = int(np.argmax(score / (1 + x)))
        else:
            j = int(np.argmax(score))
        a, b = int(lower[j]), int(upper[j])
        h = int(np.floor(x[j]))
        check(a <= h < b)
        children = [(a, h), (h + 1, b)]
        if f[j] >= 0.5:
            children.reverse()
        for lo, hi in children:
            if e.rounds - root >= budget:
                break
            check(e.h.changeColBounds(j, lo, hi) == e.ok)
            lower[j], upper[j] = lo, hi
            visit(depth + 1)
        check(e.h.changeColBounds(j, a, b) == e.ok)
        lower[j], upper[j] = a, b

    visit(0)
    return winner, high, e.rounds - root

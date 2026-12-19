"""Learn implications by training support and solve token-independent fact panels."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .edge_data import codes, gold, pairs
from .native import extension

QUANT = 1 << 20
DENOM = 2520
SCALE = QUANT * DENOM
DEGREE = 96
MODES = ("direct", "upper", "lower", "field")


def quantize(x):
    a = np.asarray(x, dtype="d")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("Check probabilities")
    return np.rint(a * QUANT).astype(np.int32)


def components(links):
    matrix = np.asarray(links)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isin(matrix, (0, 1)).all():
        raise ValueError("Need a directed adjacency matrix")
    same = matrix.astype(bool)
    reach = same.copy()
    np.fill_diagonal(reach, True)
    n = len(matrix)
    for k in range(n):
        reach |= reach[:, k, None] & reach[k, None, :]
    close = reach | reach.T
    done = set()
    groups = []
    for i in range(n):
        if i in done:
            continue
        queue = [i]
        done.add(i)
        for v in queue:
            for j in np.flatnonzero(close[v]):
                if j not in done:
                    queue.append(int(j))
                    done.add(int(j))
        if len(queue) > 1:
            if len(queue) > 10:
                raise ValueError("Component too large for fixed denominator")
            groups.append(tuple(sorted(queue)))
    return reach, tuple(groups)


def train_counts(training):
    """The denominator is the number of antecedent triples, not documents."""
    totals = np.zeros(DEGREE, dtype=np.int64)
    linked = np.zeros((DEGREE, 2 * DEGREE), dtype=np.int64)
    index = {k: i for i, k in enumerate(codes())}
    for doc in training:
        both = defaultdict(list)
        for i, k, j in gold(doc):
            both[min(i, j), max(i, j)].append((i > j, index[k]))
        for found in both.values():
            for a, r in found:
                totals[r] += 1
                for b, s in found:
                    if (a, r) != (b, s):
                        linked[r, s + DEGREE * int(a != b)] += 1
    return totals, linked


class Law:
    def __init__(self, total, associated, min_count=25):
        n = DEGREE
        if total.shape != (n,) or associated.shape != (n, 2 * n):
            raise ValueError("Expect 96 property counts")
        self.total = total.copy()
        self.freq = associated.copy()
        if (
            min_count < 1
            or (total < 0).any()
            or (associated < 0).any()
            or (associated > total[:, None]).any()
        ):
            raise ValueError("Check implication counts")
        rules = (total[:, None] == associated) & (total[:, None] >= min_count)
        self.rules = tuple(zip(*np.nonzero(rules), strict=True))
        self.links = np.concatenate([rules, np.roll(rules, n, axis=1)])
        self.reach, self.groups = components(self.links)
        self.graphs = [
            (cols, extension("edge_hull").System(self.links[np.ix_(cols, cols)].astype(np.int32)))
            for cols in self.groups
        ]
        self.raw = np.hstack([associated[:, :n], associated[:, n:]])
        self.mapping = [
            (i, np.flatnonzero(self.reach[i])) for i in range(n) if self.reach[i].sum() > 1
        ]

    def expanded(self, raw, reverse):
        """One pass suffices because reach already includes every path."""
        if raw.ndim != 2 or raw.shape[1] != DEGREE or raw.dtype != bool or len(raw) != len(reverse):
            raise ValueError("Check mask")
        allowed = raw.copy()
        for i, targets in self.mapping:
            rows = np.flatnonzero(raw[:, i])
            if not len(rows):
                continue
            for j in targets:
                if i != j:
                    allowed[rows if j < DEGREE else reverse[rows], j % DEGREE] = True
        return allowed


def reverse_order(n):
    h, t = pairs(n)
    return t * (n - 1) + h - (h > t)


@dataclass
class Instance:
    indices: np.ndarray
    machine: object
    order: np.ndarray

    def methods(self, weights, checks=()):
        """All four methods on identical candidate probabilities. Last slot is null."""
        w = np.ascontiguousarray(weights[self.indices], dtype=np.int32)
        z = self.machine.project(w)
        a = w.astype(np.int64) * DENOM
        up = a.copy()
        down = a.copy()
        for i, j in zip(*self.order.nonzero(), strict=True):
            if i != j:
                up[:, j] = np.maximum(up[:, j], a[:, i])
                down[:, i] = np.minimum(down[:, i], a[:, j])
                if np.any(z[:, i] > z[:, j]):
                    raise ArithmeticError("Infeasible projection")
        if np.any(z < down) or np.any(z > up) or np.any((self.indices < 0) & (z != 0)):
            raise ArithmeticError("Candidate support or bracketing failed")
        if not np.array_equal(a.sum(1), z.sum(1)):
            raise ArithmeticError("Projection failed to conserve total")
        for p in checks:
            if not np.array_equal(z > p, self.machine.direct(w, int(p))):
                raise ArithmeticError("Direct closure disagrees")
        return up, down, z


class Panel:
    """Map sparse candidates in document order to copies of the repeated rule graph."""

    def __init__(self, law, sizes, global_index):
        self.law = law
        self.n = len(global_index)
        self.groups = []
        index = np.asarray(global_index, dtype=np.int64)
        total = sum(n * (n - 1) * DEGREE for n in sizes)
        if (
            index.ndim != 1
            or (np.diff(index) <= 0).any()
            or (index < 0).any()
            or (index >= total).any()
        ):
            raise ValueError("Expected distinct sorted full-panel indices")
        rev = []
        start = 0
        for n in sizes:
            other = reverse_order(n)
            rev.append(start + other)
            start += len(other)
        reverse = np.concatenate(rev) if rev else np.array([], dtype=np.int64)
        row, prop = divmod(index, DEGREE)
        other = reverse[row]
        pair = np.minimum(row, other)
        node = prop + DEGREE * (row > other)
        kind = np.full(2 * DEGREE, -1, dtype=np.int32)
        pos = np.zeros(2 * DEGREE, dtype=np.int32)
        for group, cols in enumerate(law.groups):
            kind[list(cols)] = group
            pos[list(cols)] = np.arange(len(cols))
        key = kind[node]
        self.active = 0
        for group, (cols, machine) in enumerate(law.graphs):
            used = np.flatnonzero(key == group)
            if not len(used):
                continue
            unique, inv = np.unique(pair[used], return_inverse=True)
            indices = np.full((len(unique), len(cols)), -1, dtype=np.int32)
            indices[inv, pos[node[used]]] = used
            order = law.reach[np.ix_(cols, cols)]
            implied = (indices >= 0).astype(np.int32) @ order
            if np.any((implied > 0) & (indices < 0)):
                raise ValueError("Implication not covered by candidates")
            self.groups.append(Instance(indices, machine, order))
            self.active += len(unique)

    def fields(self, source, checks=()):
        if (
            source.shape != (self.n,)
            or source.dtype != np.int32
            or np.any(source < 0)
            or np.any(source > QUANT)
        ):
            raise ValueError("Quantized probability for every candidate required")
        direct = source.astype(np.int64) * DENOM
        w = np.append(source, np.int32(0))
        result = {mode: direct.copy() for mode in MODES}
        for part in self.groups:
            real = part.indices >= 0
            idx = part.indices[real]
            for k, values in zip(MODES[1:], part.methods(w, checks), strict=True):
                result[k][idx] = values[real]
        return result

    def violations(self, values):
        """Count ordered reachability constraints violated at some strict cutoff."""
        if values.shape != (self.n,):
            raise ValueError("Check values")
        units = np.append(values, 0)
        return sum(
            int((a[:, i] > a[:, j]).sum())
            for part in self.groups
            for a in [units[part.indices]]
            for i, j in zip(*part.order.nonzero(), strict=True)
            if i != j
        )

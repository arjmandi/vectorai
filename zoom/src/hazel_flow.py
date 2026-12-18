"""Literal-prefix decisions, distinct from correctness of the selected evidence."""

from dataclasses import dataclass

import numpy as np

from .hazel import END, MAX, Tree, tail
from .petal import check


def logsum(x):
    high = x.max()
    return high + np.log(np.exp(x - high).sum())


@dataclass
class Layout:
    ids: np.ndarray
    paths: tuple
    mask: np.ndarray
    groups: list

    @classmethod
    def make(cls, tree):
        parents = tree.parents()
        paths = tuple(tree.tokens[k] for k in parents[1:])
        loc = {x: i for i, x in enumerate(paths)}
        check(len(paths) == len(loc))
        n = len(paths)
        m = np.zeros((n, n), bool)
        groups = []
        d = 0
        ids = []
        for i, x in enumerate(paths):
            ids.append(x[-1])
            if len(x) > d:
                check(len(x) == d + 1)
                groups.append(i)
                d += 1
            check(len(x) == d)
            j = [loc[x[:k]] for k in range(1, len(x) + 1)]
            check(j[-1] == i and all(j[k] < j[k + 1] for k in range(d - 1)))
            m[i, j] = True
            check(tuple(ids[p] for p in j) == x)
        return cls(np.array(ids, "i"), paths, m, groups + [n])


def edges(tree):
    parents = tree.parents()
    rows = []
    for i, k in enumerate(parents):
        rows.extend((i, t, v) for t, v in tree.edges[k].items())
    r = np.asarray(rows, "i")
    check(np.array_equal(r[:, 2], np.arange(1, len(tree.tokens))))
    return r


def laws(tree, logp):
    """Probability per legal prefix and physical address for every observed resolution."""
    parents = tree.parents()
    check(len(logp) == len(tree.tokens) - 1 and np.isfinite(logp).all() and (logp <= 1e-5).all())
    streams = np.zeros((len(tree.tokens), 2), "d")
    local = []
    for k in parents:
        children = list(tree.edges[k].values())
        ix = np.array(children)
        q = np.asarray(logp[ix - 1], "d")
        norm = logsum(q)
        check(norm <= 1e-4)
        local.append(norm)
        streams[ix] = streams[k] + np.column_stack([q, q - norm])
    lengths = np.array([len(i) for i in tree.members])
    loc = tree.reached[:, 1:]
    by_word = streams[loc] - np.log(lengths[loc, None])
    check(np.allclose(np.exp(by_word[:, :, 1]).sum(0), 1.0, rtol=0, atol=1e-10))
    return by_word, streams, np.array(local)


def nomination(tree, logp, count):
    word, _, _ = laws(tree, logp)
    return np.argsort(-word[:, -1, 1], kind="stable")[:count]


def site(tree, logp):
    """First and last non-root decision of each length and the most likely split."""
    _, streams, _ = laws(tree, logp)
    p = tree.parents()
    keep = set()
    for d in range(1, MAX):
        q = [i for i in p if len(tree.tokens[i]) == d]
        if q:
            keep.update((q[0], q[-1]))
    alternatives = [i for i in p[1:] if len(tree.edges[i]) > 1]
    if alternatives:
        keep.add(max(alternatives, key=lambda i: streams[i, 1]))
    return sorted(keep)


@dataclass
class Extension:
    """Full replayable tokens up to the diagnostic word limit, plus legal cut locations."""

    row: int
    ids: list
    bounds: np.ndarray
    absent: int
    words: int

    @classmethod
    def make(cls, t, pieces, item, idx, cap):
        ids, stops = tail(t, pieces, item)
        n = min(cap, len(stops))
        cuts = []
        for j, k in enumerate(stops[:n]):
            if k:
                cuts.append((j + 1, k - 1, ids[k] if k < len(ids) else END))
        z = np.array(cuts, "i").reshape(-1, 3)
        check(len(z) > 0 and (np.diff(z[:, 1]) > 0).all())
        return cls(int(idx), ids[: int(z[-1, 1]) + 1], z, n - len(z), n)


def output_targets(trials):
    positions = []
    labels = []
    start = 0
    for v in trials:
        positions.extend(start + v.bounds[:, 1])
        labels.extend(v.bounds[:, 2])
        start += len(v.ids)
    m = np.arange(len(positions))
    edge = np.column_stack(
        [np.repeat(m, 2), np.column_stack([np.full(len(m), END), labels]).ravel()]
    )
    return np.asarray(positions, "i"), edge.astype("i")


def audit(tree, base, other, chosen):
    ptr = edges(tree)
    y = []
    for i in chosen:
        mask = ptr[:, 0] == i
        a, b = base[mask], other[mask]
        check(a.shape == b.shape and len(a) > 0)
        gap = float(np.max(np.abs(a - b)))
        log = float(np.max(np.abs((a - logsum(a)) - (b - logsum(b)))))
        y.append((i, len(a), gap, log, int(a.argmax() != b.argmax())))
    return y


def make(row):
    ids, pieces, z = row
    f = np.array(z, "i")
    tree = Tree.make(f[:, 6:])
    return ids, pieces, f, tree

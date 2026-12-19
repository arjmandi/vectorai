"""What a constant per-book bias can and cannot explain in four saved scores."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np


def check(ok, *msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Comparison:
    # Each column belongs to the second book and each row to the first.
    outcome: np.ndarray
    frontier: np.ndarray


def compare(first, second):
    """The two sides contain exact per-question differences of the two title scores."""
    n, m = len(first), len(second)
    check(n > 0 and m > 0)
    rank = {v: i for i, v in enumerate(sorted(set(first) | set(second)))}
    a = np.array([rank[x] for x in first])
    b = np.array([rank[x] for x in second])
    pair = np.sign(a[:, None] - b) + 1
    # At least j correct on side a requires threshold <= j-th largest gap there.
    # Every item on side b at/below that gap might also win, including ties.
    frontier = np.r_[m, np.searchsorted(np.sort(b), np.sort(a)[::-1], side="right")]
    check(np.all(np.diff(frontier) <= 0))
    return Comparison(pair.astype(np.uint8), frontier)


def ceiling(counts, comparisons):
    """Exact maximum of the independent count relaxation for four books."""
    check(len(counts) == 4 and min(counts) > 0)
    check(set(comparisons) == set(combinations(range(4), 2)))
    f = {k: v.frontier for k, v in comparisons.items()}
    for (a, b), z in f.items():
        check(
            len(z) == counts[a] + 1 and z[0] == counts[b] and z[-1] >= 0 and np.all(np.diff(z) <= 0)
        )
    # When c0 and c1 are fixed, book 2 can use counts <= U, book 3 counts <= V.
    # Precompute max_{0<=k<=U} k + min(V, f23(k)). No relaxation beyond the six frontiers.
    k = np.arange(counts[2] + 1)
    last = np.arange(counts[3] + 1)
    tail = np.maximum.accumulate(k[:, None] + np.minimum(last, f[2, 3][:, None]), axis=0)
    x = np.arange(counts[0] + 1)[:, None]
    y = np.arange(counts[1] + 1)[None, :]
    u = np.minimum(f[0, 2][x], f[1, 2][y])
    v = np.minimum(f[0, 3][x], f[1, 3][y])
    value = x + y + tail[u, v]
    return int(np.max(value[y <= f[0, 1][x]]))


def evaluate(raw, owner, lengths, draws=None):
    """Use integer ranks on the exact fractions encoded in each input, even near ties."""
    n = len(owner)
    check(
        raw.shape == (n, 4)
        and lengths.shape == (n,)
        and np.isfinite(raw).all()
        and (lengths > 0).all()
        and lengths.dtype.kind in "iu"
        and set(owner) == set(range(4))
    )
    idx = [np.flatnonzero(owner == i) for i in range(4)]
    counts = tuple(map(len, idx))
    pairs = {}
    acc = []
    if draws is not None:
        check(len(draws) == len(idx))
        check(all(np.shape(d) == (len(draws[0]), len(z)) for d, z in zip(draws, idx, strict=True)))
    for a, b in combinations(range(4), 2):

        def difference(i, a=a, b=b):
            x = Fraction.from_float(float(raw[i, a]))
            y = Fraction.from_float(float(raw[i, b]))
            return (x - y) / int(lengths[i])

        comp = compare([difference(i) for i in idx[a]], [difference(j) for j in idx[b]])
        pairs[a, b] = comp
        if draws is not None:
            wins = draws[a] @ comp.outcome.astype("d")
            acc.append(np.einsum("ni,ni->n", wins, draws[b]) / (2 * comp.outcome.size))
    relaxed = ceiling(counts, pairs)
    pred = np.argmax(raw, axis=1)
    correct = int(np.sum(pred == owner))
    check(max(correct, max(counts)) <= relaxed <= n)
    totals = [c.outcome.size for c in pairs.values()]
    wins = [int(c.outcome.sum()) for c in pairs.values()]
    mean = float(np.mean(np.asarray(wins) / (2 * np.asarray(totals))))
    result = dict(
        requests=n,
        first=correct,
        distinct=len(np.unique(pred)),
        offset_bound=relaxed,
        pairs=sum(totals),
        pooled=sum(wins) / (2 * sum(totals)),
        average=mean,
    )
    bootstrap = None if draws is None else np.mean(acc, axis=0)
    return result, pairs, bootstrap

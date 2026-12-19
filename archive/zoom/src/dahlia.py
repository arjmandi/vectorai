"""Exact ceilings on marked paragraph recovery along an immutable excerpt path."""

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

CAPS = (48, 112, 224, 512, 1024, 1536, 4096)
DEPTHS = (8, 32, 64, 128, 512)
COMMON = (512, 1024, 4096)


@dataclass(frozen=True)
class Bound:
    available: int
    minimum: int | None
    separate: tuple[int, ...]
    joint: tuple[int, ...]
    short: tuple[int, ...]


def compress(pairs):
    """Only undominated copies of an identical set of marks can be useful."""
    least = {}
    for mask, w in pairs:
        m, c = int(mask), int(w)
        if c <= 0 or c != w or m < 0 or m != mask:
            raise ValueError("Invalid address weight or label")
        if m and (m not in least or c < least[m]):
            least[m] = c
    return tuple(sorted(least.items()))


def ceiling(need, pairs, caps=CAPS):
    return solve(need, compress(pairs), tuple(caps))


@lru_cache(maxsize=16384)
def solve(need, profile, caps=CAPS):
    if need not in range(1, 5) or any(m >= 1 << need for m, _ in profile):
        raise ValueError("Invalid evidence requirement")
    if len(caps) < 3 or not (
        0 < caps[0] and all(a < b for a, b in zip(caps, caps[1:], strict=False))
    ):
        raise ValueError("Expected three or more increasing caps")

    # Shortest cost for every union, independent of the order of presentation.
    dist = {0: 0}
    for m, c in profile:
        for prev, w in list(dist.items()):
            v = prev | m
            if v not in dist or w + c < dist[v]:
                dist[v] = w + c
    available = max(dist).bit_count()  # the union of all marks contains every submask
    minimum = dist.get((1 << need) - 1)
    target = tuple(max(m.bit_count() for m, w in dist.items() if w <= limit) for limit in caps)
    # A nested path is a growing prefix along some order. A noncontributing
    # address can always be deleted. At most four strictly growing steps remain.
    best = (0,) * len(caps)
    short = best[:3]

    def visit(m, w, counts):
        nonlocal best, short
        if (sum(counts), counts) > (sum(best), best):
            best = counts
        if (sum(counts[:3]), counts[:3]) > (sum(short), short):
            short = counts[:3]
        if best == target or m.bit_count() == available:
            return
        for bit, cost in profile:
            x = m | bit
            pos = bisect_left(caps, w + cost)
            if x != m and pos < len(caps):
                visit(x, w + cost, counts[:pos] + (x.bit_count(),) * (len(caps) - pos))
                if best == target:
                    break

    visit(0, 0, best)
    if any(u > v for u, v in zip(best, target, strict=False)) or any(
        u > v for u, v in zip(short, target, strict=False)
    ):
        raise ArithmeticError("Path exceeds independent ceiling")
    return Bound(available, minimum, target, best, short)


def pack(cost, marks, caps=CAPS):
    """Batched skip-if-too-long, preserving the earlier selection at each cap."""
    if cost.ndim != 2 or cost.shape != marks.shape or cost.dtype.kind not in "iu" or not cost.size:
        raise ValueError("Invalid nomination array")
    if np.any(cost <= 0) or marks.dtype.kind not in "iu" or np.any((marks < 0) | (marks > 15)):
        raise ValueError("Invalid words or marks")
    if caps[0] <= 0 or np.any(np.diff(caps) <= 0):
        raise ValueError("Invalid caps")
    taken = np.zeros_like(cost, bool)
    spend = np.zeros(cost.shape[0], "i")
    seen = np.zeros(cost.shape[0], "B")
    least = cost.min(1)
    fractions = []
    charges = []
    for limit in caps:
        for j in range(cost.shape[1]):
            if not np.any(spend + least <= limit):
                break
            ok = ~taken[:, j] & (spend + cost[:, j] <= limit)
            taken[:, j] |= ok
            spend += np.where(ok, cost[:, j], 0).astype("i")
            seen |= np.where(ok, marks[:, j], 0).astype("B")
        charges.append(spend.copy())
        fractions.append(np.bitwise_count(seen))
    return np.stack(fractions, axis=1), np.stack(charges, axis=1)


def pools(need, marks, words, ids, depths=DEPTHS, caps=CAPS):
    """Depth by method by question. Last method is the all-order union oracle."""
    if (
        ids.ndim != 3
        or ids.shape[1] != len(need)
        or any(m <= 0 for m in depths)
        or max(depths) > ids.shape[2]
    ):
        raise ValueError("Invalid candidate sets")
    if np.any(ids < -1) or np.any(ids >= len(words)):
        raise ValueError("Invalid source address")
    valid = ids >= 0
    if np.any(np.diff(valid.astype(int), axis=-1) > 0):
        raise ValueError("Invalid rank suffix")
    ordered = np.sort(ids.astype(int), axis=-1)
    if np.any((ordered[:, :, 1:] == ordered[:, :, :-1]) & (ordered[:, :, 1:] >= 0)):
        raise ValueError("Duplicate candidate")
    cost = np.where(valid, words[ids], max(caps) + 1).astype("i")
    bits = np.where(valid, marks[np.arange(len(need))[None, :, None], ids], 0).astype("B")
    shape = (len(depths), ids.shape[0] + 1, len(need))
    eligible = np.empty(shape, "B")
    bound = np.empty((*shape, len(caps)), "B")
    shown = np.empty((len(depths), *ids.shape[:2], len(caps)), "B")
    paid = np.empty_like(shown, dtype="i")
    for d, depth in enumerate(depths):
        co = cost[:, :, :depth].reshape(-1, depth)
        ma = bits[:, :, :depth].reshape(-1, depth)
        x, y = pack(co, ma, caps)
        shown[d] = x.reshape(shown[d].shape)
        paid[d] = y.reshape(paid[d].shape)
        for q, n in enumerate(need):
            pairs = []
            for j in range(ids.shape[0] + 1):
                if j < ids.shape[0]:
                    b = bits[j, q, :depth]
                    idx = np.nonzero(b)[0]
                    profile = tuple(zip(b[idx].tolist(), cost[j, q, idx].tolist(), strict=True))
                    pairs.extend(profile)
                else:
                    profile = pairs
                opt = ceiling(int(n), profile, caps)
                eligible[d, j, q] = opt.available
                bound[d, j, q] = opt.separate
    if np.any(shown > bound[:, :-1]) or np.any(bound[:, :-1] > bound[:, [-1]]):
        raise ArithmeticError("Inconsistent bounds")
    return eligible, bound, shown, paid


def ledger(need, all_access, whole, pool_access, pool, reading):
    """Split each lost full set into exactly one charge, always in this order."""
    steps = np.array([all_access, whole, pool_access, pool, reading]) == need
    # No order between a width restriction on the book and unrestricted pool access.
    if (
        np.any(steps[1] & ~steps[0])
        or np.any(steps[2] & ~steps[0])
        or np.any(steps[3] & ~(steps[1] & steps[2]))
        or np.any(steps[4] & ~steps[3])
    ):
        raise ValueError("Infeasible success")
    return np.diff(np.r_[len(need), np.logical_and.accumulate(steps).sum(axis=1), 0]) * (-1)


def paired(groups, metrics, seed=370131, r=10000):
    """Question weighting within each draw. Reselect the best order in each column."""
    if r < 2000 or not len(groups):
        raise ValueError("Insufficient paired panels")
    labels, inv = np.unique(np.where(groups == 37, 35, groups), return_inverse=True)
    by = (np.arange(len(labels))[:, None] == inv[None, :]).astype("d")
    draw = np.random.default_rng(seed).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), r
    )
    weights = np.vstack([np.ones(len(labels)), draw])
    denom = (weights @ by.sum(axis=1))[:, None]
    return {k: (100 * (weights @ (by @ v)) / denom).max(axis=1) for k, v in metrics.items()}


def interval(delta):
    a, b = np.quantile(delta[1:], [0.025, 0.975])
    return dict(gain=delta[0], lo=a, hi=b)

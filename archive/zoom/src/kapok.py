"""Proposal identities from unmarked pages. A source location is not a string."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .almond_read import MODES
from .caraway_scope import Scope
from .chervil import original_spans
from .ginkgo import price
from .guten import check
from .lupine_inputs import lock
from .lupine_inputs import observed as single
from .mulberry import Page
from .oregano import ARMS, CAP, K
from .oregano_field import Law
from .oregano_records import observed

SOURCES = (*ARMS, *MODES, "average")
SIZES = {"fit": 2615, "val": 887, "eval": 7830}
MAX = 16
BOUND = MAX * (K * len(ARMS) + 2 * (len(MODES) + 1))
WEIGHT = 1 << np.arange(MAX, dtype="i8")


def aligned(part):
    check(part in SIZES)
    lock(part)
    for (p, readers), roles in zip(single(part), observed(part), strict=True):
        check(p.shard == roles[0].shard and p.j == roles[0].j)
        for q in roles:
            check(p.s["id"] == q.s["id"] and np.array_equal(p.ids, q.ids) and p.w == q.w)
        for r in [*readers, *(q.info for q in roles)]:
            check(all(np.array_equal(p.info[t], r[t]) for t in ("data", "sizes", "ptr")))
        yield p, readers, roles


def leaders(scores, sizes, mask):
    """Two distinct single intervals per head. Row-major order matches the published tie rule."""
    n = len(scores)
    check(scores.shape == (n, len(MODES), 2) and len(sizes) == n and mask.shape == (n, 2))
    check((sizes >= 0).all() and np.isfinite(scores).all())
    ptr = np.r_[0, np.cumsum(sizes)]
    start = np.flatnonzero((sizes > 0) & mask[:, 0])
    stop = 1 + np.flatnonzero((sizes > 0) & mask[:, 1])
    cost = ptr[stop][None, :] - ptr[start][:, None]
    u, v = np.where((cost > 0) & (cost <= CAP))
    if not len(u):
        return np.empty((0, len(MODES) + 1, 2), dtype="i")
    a, b = start[u], stop[v]
    x = scores.astype("d")
    y = np.concatenate((x, x.mean(1, keepdims=True)), axis=1)
    values = y[a, :, 0] + y[b - 1, :, 1]
    result = []
    for _ in range(min(2, len(a))):
        top = values.argmax(0)
        result.append(np.stack([a[top], b[top]], axis=1))
        values[top, np.arange(len(top))] = -np.inf
    return np.stack(result).astype("i")


def many(law):
    z = law.solve()
    law.check(z)
    visible = np.isfinite(z.best[:, 1:])
    for i, k in zip(*np.nonzero(visible), strict=True):
        seq = z.path[i, k, : k + 1]
        a = law.position[seq[:, 0]]
        b = law.position[seq[:, 1]] + 1
        yield int(i), tuple(zip(map(int, a), map(int, b), strict=True))


def proposals(p, readers, roles, page):
    for j, r in enumerate(roles):
        law = Law.from_reader(page, r)
        for i, v in many(law):
            yield v, j, 0, i
    x = np.stack([r["score"] for r in readers], axis=1)
    data = p.info
    for i, (left, r) in enumerate(data["data"][:, :2]):
        a, b = data["ptr"][i : i + 2]
        mask = np.column_stack([page.legal[left:r], page.legal[left + 1 : r + 1]])
        top = leaders(x[a:b], data["sizes"][a:b], mask)
        for k, ranks in enumerate(top):
            for j, (s, t) in enumerate(ranks):
                yield ((int(s + left), int(t + left)),), j + len(roles), k, i


def bitset(x):
    check(x.ndim == 2 and x.shape[1] <= MAX)
    return (x.astype("i8") @ WEIGHT[: x.shape[1]]).astype("u2")


def unpack(v, n=MAX):
    check(0 <= n <= MAX)
    return (v[..., None] & WEIGHT[:n]) != 0


def merge(rows, windows):
    nominations = defaultdict(lambda: np.zeros((2, len(SOURCES)), dtype="u2"))
    for v, j, k, i in rows:
        check(0 <= i < len(windows) and 0 <= k < 2 and 0 <= j < len(SOURCES) and 1 <= len(v) <= K)
        check(j >= len(ARMS) or not k)
        check(not int(nominations[v][k, j]) & (1 << i))
        nominations[v][k, j] |= 1 << i
    units = sorted(nominations)
    n = len(units)
    check(n <= BOUND)
    vote = np.stack([nominations[u] for u in units]) if n else np.empty((0, 2, len(SOURCES)), "u2")
    check(not (vote[:, 0] & vote[:, 1]).any())
    a, b = windows.T
    start = np.asarray([u[0][0] for u in units], "i")
    last = np.asarray([u[-1][1] for u in units], "i")
    support = bitset((a[None, :] <= start[:, None]) & (last[:, None] <= b[None, :]))
    owned = np.bitwise_or.reduce(vote, axis=(1, 2))
    check((owned > 0).all() and (owned & ~support == 0).all())
    return units, vote, support


@dataclass
class Bank:
    words: np.ndarray
    orig: np.ndarray
    counts: np.ndarray
    cost: np.ndarray
    vote: np.ndarray
    support: np.ndarray

    @classmethod
    def make(cls, p, readers, roles):
        page = Page.from_reader(p)
        windows = p.info["data"][:, :2]
        units, vote, support = merge(proposals(p, readers, roles, page), windows)
        n = len(units)
        guard = Scope.make(p.bits, "wide")
        words = np.full((n, K, 2), -1, "i")
        orig = np.full_like(words, -1)
        cost = np.zeros(n, "i")
        counts = np.array(list(map(len, units)), dtype="i1")
        for i, u in enumerate(units):
            check(page.witness(u, CAP))
            words[i, : len(u)] = u
            orig[i, : len(u)] = original_spans(page.ids, u)
            cost[i] = price(u, guard)
        mask = np.arange(K)[None, :] < counts[:, None]
        check(np.array_equal(page.ids.searchsorted(orig[mask]), words[mask]))
        check(((words[:, :, 1] - words[:, :, 0]).sum(1) <= cost).all())
        return cls(words, orig, counts, cost, vote, support)

    def verify(self, z, i):
        """Recover all sealed JUTE count winners including their witness and price."""
        unit = {v.tobytes(): j for j, v in enumerate(self.words)}
        check(len(unit) == len(self.words))
        for r in range(len(ARMS)):
            for k in range(K):
                cost = z["costs"][i, r, k]
                if cost < 0:
                    check(not self.vote[self.counts == k + 1, 0, r].any())
                    continue
                idx = unit[z["words"][i, r, k].tobytes()]
                witness = int(z["key"][i, r, k] // K)
                check(self.counts[idx] == k + 1 and self.cost[idx] == cost)
                check(int(self.vote[idx, 0, r]) & (1 << witness))

    def arrays(self):
        return vars(self)

    def unit(self, i):
        return tuple(map(tuple, self.words[i, : self.counts[i]]))

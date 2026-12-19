"""Give every return rule to the corresponding fixed reader, then freeze adaptive choices."""

from dataclasses import dataclass

import numpy as np

from .guava import Bursts
from .guten import check
from .lychee import ARMS, bids
from .lychee_grade import CATALOG
from .lychee_grade import Study as Prior
from .lychee_grade import selection as previous
from .mango_grade import FIELDS, denominators
from .mint_rules import DEPTH, MAIN, NAMESP, PATHS, RULES, SCOPE, N
from .papaya_grade import metrics
from .papaya_order import SEED
from .quince_fixed import FREE

ORIGINAL = 54516
SHAPE = (len(PATHS), DEPTH, N)
SIZE = ORIGINAL + int(np.prod(SHAPE))
check(SIZE == 131316)
ALLOW = (48, 52, 55, 64)
PARTS = ("posterior", "premium", "credit", "scope", "location", "bonus")


def index(a, j):
    return int(a * N + j)


def fixed_index(k):
    check(ORIGINAL <= k < SIZE)
    a, d, j = np.unravel_index(k - ORIGINAL, SHAPE)
    return int(a), int(d) + 1, int(j)


def controls():
    out = {"primary": (index(0, MAIN), 48)}
    for a, name in enumerate(NAMESP[1:], 1):
        out[name] = (index(a, MAIN), 48)
    default = RULES[MAIN]
    for j, other in enumerate(RULES):
        change = [p for p, (x, y) in enumerate(zip(default, other, strict=True)) if x != y]
        if len(change) == 1:
            label = PARTS[change[0]] + "_" + str(j)
            out[label] = (index(0, j), 48)
    for k in ALLOW[1:]:
        out["primary_" + str(k)] = (index(0, MAIN), k)
    return out


def choose(limit, totals, ref):
    check(totals.shape == (len(PATHS), N, 4) and np.isfinite(totals).all())
    q = totals.reshape(-1, 4) / denominators(limit)[:4]
    check((q >= -1e-10).all() and (q <= 1 + 1e-10).all())
    loss = np.maximum(0, (ref - 0.01 - q).max(1))
    loss[loss < 1e-12] = 0

    def best(ix):
        order = np.lexsort((ix, -q[ix, 0], loss[ix]))
        return int(ix[order[0]])

    out = controls()
    seq = np.arange(len(q))
    for a, label in enumerate(NAMESP):
        pool = seq[seq // N == a]
        out["fit_" + label] = (best(pool), 48)
        for tag in SCOPE:
            candidates = pool[np.array([z[3] == tag for z in RULES])]
            out["fit_" + label + "_" + tag] = (best(candidates), 48)
    winner = best(seq)
    for k in ALLOW:
        out["overall_" + str(k)] = (winner, k)
    return out


def selection(x):
    return {str(k): (int(i), int(b)) for k, (i, b) in zip(x["roles"], x["selected"], strict=True)}


def collapse(d):
    check(d.ndim == 2 and d.dtype == np.dtype("u1"))
    x = np.ascontiguousarray(d).view(np.dtype("V" + str(d.shape[1]))).ravel()
    _, i, j = np.unique(x, return_index=True, return_inverse=True)
    j = j.ravel()
    check(np.array_equal(d[i[j]], d))
    return i, j


def by_article(d, menu, cluster):
    """Participant-wise scores with repeat return rules expanded after aggregation."""
    u, v = collapse(d)
    k, n = d.shape
    check(menu.shape == (n, 9, 6) and cluster.shape == (n,) and d.max() < 9)
    order = np.argsort(cluster, kind="stable")
    counts = np.bincount(cluster)
    check((counts > 0).all())
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    y = np.empty((len(u), len(counts), 6), "d")
    for h in range(0, len(u), 96):
        z = d[u[h : h + 96]][:, order]
        w = menu[order, z]
        y[h : h + len(z)] = np.add.reduceat(w, offsets, axis=1)
    return y[v], len(u)


def selected_actions(d, levels):
    k, n = d.shape[1:]
    check(len(levels) == n and (levels >= 0).all() and (levels <= DEPTH).all())
    out = np.full((k, n), 8, "u1")
    rows = np.flatnonzero(levels)
    out[:, rows] = d[levels[rows] - 1, :, rows].T
    return out


@dataclass
class Study:
    base: Prior
    choices: np.ndarray
    menu: np.ndarray
    incumbent: np.ndarray

    @property
    def book(self):
        return self.base.book

    @classmethod
    def load(cls, base, d, raw, group, order, earlier):
        n = len(base.book.cluster)
        check(d.shape == (*SHAPE, n) and np.array_equal(earlier["limit"], base.book.limit))
        menus = []
        before = []
        i = np.arange(n)
        old = previous(earlier)
        for a, p in enumerate(PATHS):
            h = CATALOG[p][1]
            reader = ARMS[h][0]
            m = FREE + reader
            win = order["win"][h]
            v, *_ = base.setup(p)
            zero = np.zeros((8, n))
            u = metrics(*(arr[m].T for arr in raw), group, zero, zero, zero)
            menu = np.concatenate([u.transpose(1, 0, 2)[:, :, :6], v[:, 0:1, :6]], axis=1)
            check(np.array_equal(v[:, 1:, :6], menu[i[:, None], win]))
            step = np.argsort(order["order"][h], axis=1)
            for k, options in enumerate(d[a]):
                check(((options == 8) | (step[i, np.minimum(options, 7)] <= k)).all())
            name = NAMESP[a]
            check(old[name] == (p, 48))
            check(np.array_equal(base.paths(p, 48), earlier["values"][list(old).index(name)]))
            menus.append(menu)
            before.append(win)
        return cls(base, d, np.stack(menus), np.stack(before))

    def fixed(self, prior):
        c = len(self.book.limit)
        check(prior.shape == (ORIGINAL, c, len(FIELDS)))
        out = np.empty((SIZE, c, len(FIELDS)), "d")
        out[:ORIGINAL] = prior
        unique = np.zeros(SHAPE[:2], "i")
        for a, p in enumerate(PATHS):
            v, *_ = self.base.setup(p)
            for depth in range(DEPTH):
                arr, num = by_article(self.choices[a, depth], self.menu[a], self.book.cluster)
                unique[a, depth] = num
                start = ORIGINAL + int(np.ravel_multi_index((a, depth, 0), SHAPE))
                part = out[start : start + N]
                part[:, :, :6] = arr
                part[:, :, 6:] = self.book.aggregate(v[:, depth + 1])[:, 6:]
                check((part[:, :, 6] == self.book.limit[:, 0] * (depth + 1)).all())
                for j in (0, MAIN, N - 1):
                    values, *_ = self.setup(index(a, j))
                    z = self.book.aggregate(values[:, depth + 1])
                    check(np.allclose(part[j], z, rtol=0, atol=1e-9))
        return out, unique

    def setup(self, i):
        a, j = divmod(i, N)
        v, *b = self.base.setup(PATHS[a])
        choices = self.choices[a, :, j].T
        v[:, 1:, :6] = self.menu[a, np.arange(len(v))[:, None], choices]
        return (v, *b)

    def amounts(self, a, b):
        n = len(self.book.cluster)
        _, initial, later, s, r = self.base.setup(PATHS[a])
        perm = np.random.default_rng(SEED).permutation(n)
        counts = [
            Bursts.make(*bids(x, later, s, r)).tally(n, n * b // 64)
            for x in (initial, initial[perm])
        ]
        return np.stack([*counts, counts[0][perm]])

    def totals(self):
        out = []
        for a in range(len(PATHS)):
            levels = self.amounts(a, 48)[0]
            d = selected_actions(self.choices[a], levels)
            y = np.empty((N, 4))
            for k in range(0, N, 96):
                z = d[k : k + 96]
                y[k : k + len(z)] = self.menu[a, np.arange(len(levels)), z, :4].sum(axis=1)
            out.append(y)
        return np.stack(out)

    def record(self, selected, reference):
        totals = None
        if selected is None:
            totals = self.totals()
            selected = choose(self.book.limit, totals, reference)
        arr = []
        for i, b in selected.values():
            a, j = divmod(i, N)
            levels = self.amounts(a, b)
            v, *_ = self.setup(i)
            vals = np.stack([self.book.aggregate(v[np.arange(len(v)), k]) for k in levels])
            check(np.array_equal(vals[:, :, 6:], self.base.paths(PATHS[a], b)[:, :, 6:]))
            if totals is not None and b == 48:
                check(np.allclose(totals[a, j], vals[0, :, :4].sum(0), rtol=0, atol=1e-8))
            arr.append(vals)
        x = dict(
            limit=self.book.limit,
            roles=np.array(list(selected)),
            selected=np.array(list(selected.values())),
            values=np.stack(arr),
        )
        if totals is not None:
            x.update(totals=totals)
        return x

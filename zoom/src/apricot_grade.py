"""Lock one insurance rule at 47 calls per 64 requests and transfer it across costs."""

from dataclasses import dataclass

import numpy as np

from .apricot import (
    ACTIONS,
    BUDGET,
    CAT,
    ENTRY,
    MAIN,
    NAMESP,
    PATHS,
    PRIOR,
    SIZE,
    TOTAL,
    details,
    offers,
    route,
)
from .guava import Bursts
from .guava_stats import paired
from .guten import check
from .lychee import bids
from .lychee_stats import extra, reallocate
from .mango_grade import FIELDS, denominators
from .mint_grade import index, selection
from .papaya_order import SEED

LABELS = ("route", "returned", "posterior", "premium", "offer", "first", "follow", "scale", "decay")
PRIMARY = CAT.index(MAIN)


def old(i):
    a, b = route(i)
    return len(CAT) + PRIOR.index((NAMESP[a], ACTIONS[b]))


def controls():
    chosen = {"primary": (PRIMARY, SIZE)}
    for b in BUDGET:
        if b != SIZE:
            chosen["primary_" + str(b)] = (PRIMARY, b)
    for i, other in enumerate(CAT):
        g = [label for label, u, v in zip(LABELS, other, MAIN, strict=True) if u != v]
        if len(g) == 1:
            chosen[g[0] + "_" + str(i)] = (i, SIZE)
    for a in range(len(CAT), TOTAL):
        for b in BUDGET:
            chosen["old_" + str(a) + "_" + str(b)] = (a, b)
    return chosen


def choose(limit, totals, ref):
    check(totals.shape == (TOTAL, 4) and np.isfinite(totals).all())
    q = totals / denominators(limit)[:4]
    check((q >= -1e-10).all() and (q <= 1.0 + 1e-10).all())
    out = controls()
    ids = np.arange(TOTAL)
    types = np.asarray([route(i)[0] for i in ids])
    for key, eps in (("tolerant", 0.01), ("strict", 0.0)):
        loss = np.maximum(0, (ref - q - eps).max(1))
        loss[loss < 1e-12] = 0.0
        for j, h in enumerate((*NAMESP, "overall")):
            ix = ids if h == "overall" else ids[types == j]
            r = np.lexsort((ix, -q[ix, 0], loss[ix]))
            pick = int(ix[r[0]])
            for b in BUDGET if h == "overall" else (SIZE,):
                out[key + "_" + h + "_" + str(b)] = (pick, b)
    return out


@dataclass
class Study:
    base: object
    cube: np.ndarray
    streams: dict

    @property
    def book(self):
        return self.base.book

    @classmethod
    def make(cls, earlier, raw):
        streams = {}
        for a, p in enumerate(PATHS):
            streams[a, 0] = earlier.setup(index(a, ENTRY))[0]
            streams[a, 1] = earlier.base.setup(p)[0]
            check(np.array_equal(streams[a, 0][:, :, 6:], streams[a, 1][:, :, 6:]))
        return cls(earlier, raw, streams)

    def setup(self, i):
        return (self.streams[route(i)], *offers(self.cube, self.base.base.ledger, i))

    def totals(self):
        n = len(self.book.cluster)
        out = np.zeros((TOTAL, 4))
        for i in range(TOTAL):
            v, x, y, a, b = self.setup(i)
            c = Bursts.make(*bids(x, y, a, b)).tally(n, n * SIZE // 64)
            check(c.sum() == n * SIZE // 64)
            out[i] = v[np.arange(n), c, :4].sum(0)
        return out

    def paths(self, i, b):
        n = len(self.book.cluster)
        v, x, y, s, r = self.setup(i)
        perm = np.random.default_rng(SEED).permutation(n)
        d = [Bursts.make(*bids(k, y, s, r)).tally(n, n * b // 64) for k in (x, x[perm])]
        d.append(d[0][perm])
        check(all(level.sum() == n * b // 64 for level in d))
        values = np.stack([self.book.aggregate(v[np.arange(n), level]) for level in d])
        return values

    def record(self, chosen, ref):
        totals = None
        if chosen is None:
            totals = self.totals()
            chosen = choose(self.book.limit, totals, ref)
        values = np.stack([self.paths(*spec) for spec in chosen.values()])
        x = dict(
            limit=self.book.limit,
            roles=np.array(list(chosen)),
            selected=np.array(list(chosen.values())),
            values=values,
        )
        if totals is not None:
            x.update(totals=totals)
        for (i, b), arr in zip(chosen.values(), values, strict=True):
            if b == SIZE and totals is not None:
                check(np.allclose(arr[0, :, :4].sum(0), totals[i], rtol=0, atol=1e-8))
            if i >= len(CAT):
                a, ret = route(i)
                if ret == 1:
                    check(np.array_equal(arr, self.base.base.paths(PATHS[a], b)))
                else:
                    prev = self.base
                    levels = prev.amounts(a, b)
                    v = self.streams[a, 0]
                    before = np.stack(
                        [self.book.aggregate(v[np.arange(len(v)), k]) for k in levels]
                    )
                    check(np.array_equal(arr, before))
        return x


def scores(stage, x, anchor, prices):
    ref = anchor.sum(0)[:4] / denominators(x["limit"])[:4]
    n, late, hard = map(int, x["limit"].sum(0))
    chosen = selection(x)
    check(all(chosen[k] == v for k, v in controls().items()))
    if stage == "tune":
        check(chosen == choose(x["limit"], x["totals"], ref))
    mean = x["values"].sum(2) / denominators(x["limit"])
    output = []
    for (role, (i, b)), vals in zip(chosen.items(), mean, strict=True):
        for k, y in zip(("reader", "shuffle", "assigned"), vals, strict=True):
            gap = max(0.0, max(ref - y[:4]))
            check(y[6] * n == n * b // 64)
            output.append(
                dict(
                    stage=stage,
                    role=role,
                    allocation=k,
                    units=b,
                    index=i,
                    **details(i),
                    n=n,
                    late_n=late,
                    hard_n=hard,
                    **dict(zip(FIELDS, y, strict=True)),
                    deficit=gap,
                    strict=int(gap <= 1e-12),
                    tolerance=int(gap <= 0.01 + 1e-12),
                    strict_ratio=prices[0.0] / y[6],
                    tol_ratio=prices[0.01] / y[6],
                )
            )
    return output


def compare(stage, study, x, w, counts, panel, anchor):
    out = []
    movement = []
    decisions = selection(x)
    evidence = {}
    for (i, b), vals in zip(decisions.values(), x["values"], strict=True):
        if (i, b) not in evidence:
            evidence[i, b] = reallocate(study, i, b, w, counts, vals)
    for role, (i, b) in decisions.items():
        pair, expected, d, change = evidence[i, b]
        before = evidence[old(i), b]
        actual, bill = pair[0]
        check(np.array_equal(before[0][0][1], bill))
        body = paired(stage, role, i, w, counts, panel, anchor, *pair)
        body += extra(body[0], "uniform", actual, expected, counts)
        body += extra(body[0], "earlier", actual, before[0][0][0], counts)
        if i != PRIMARY:
            body += extra(body[0], "primary", actual, evidence[PRIMARY, b][0][0][0], counts)
        out += body
        movement.append(
            dict(
                stage=stage,
                role=role,
                index=i,
                units=b,
                mean_changed_pct=change,
                **{"depth_" + str(k): int(t) for k, t in enumerate(d)},
                calls=int(bill[0]),
                opening=int(sum(d[1:])),
                repeat=int(bill[0] - sum(d[1:])),
            )
        )
    return out, movement

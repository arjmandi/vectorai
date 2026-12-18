"""Select the opening on one queue and rebuild each 2,048-based allowance on transfer."""

from dataclasses import dataclass

import numpy as np

from .guava import Bursts
from .guava_stats import paired, run_queue
from .guten import check
from .lychee import bids
from .lychee_stats import extra, uniform_mean
from .mango_grade import FIELDS, denominators
from .mint_grade import index, selection
from .nectarine import (
    BASE,
    BUDGET,
    CAT,
    DEFAULT,
    ENTRY,
    MAIN,
    NAMESP,
    PATHS,
    PRIMARY,
    SIZE,
    details,
    get,
    old,
    openings,
    route,
)
from .papaya_order import SEED

TOTAL = len(CAT)
LABELS = ("route", "returned", "risk", "premium", "distance", "scale")


def budget(n, b):
    return n * b // BASE


def controls():
    chosen = {"primary": (PRIMARY, SIZE)}
    for b in BUDGET:
        if b != SIZE:
            chosen["primary_" + str(b)] = (PRIMARY, b)
    for i, other in enumerate(CAT):
        g = [label for label, u, v in zip(LABELS, other, MAIN, strict=True) if u != v]
        if len(g) == 1 and other[2:] != DEFAULT:
            chosen[g[0] + "_" + str(i)] = (i, SIZE)
    for a, spec in enumerate(CAT):
        if spec[2:] != DEFAULT:
            continue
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
        instance = cls(earlier, openings(raw, earlier.base.ledger), streams)
        for i, _b in controls().values():
            if i == old(i):
                a, ret = route(i)
                prior = earlier.setup(index(a, ENTRY)) if ret == 0 else earlier.base.setup(PATHS[a])
                now = instance.setup(i)
                check(all(np.array_equal(u, v) for u, v in zip(prior, now, strict=True)))
        return instance

    def setup(self, i):
        return (self.streams[route(i)], *get(i, self.cube, self.base.base.ledger))

    def totals(self):
        n = len(self.book.cluster)
        out = np.zeros((TOTAL, 4))
        for i in range(TOTAL):
            v, x, y, a, b = self.setup(i)
            c = Bursts.make(*bids(x, y, a, b)).tally(n, budget(n, SIZE))
            check(c.sum() == budget(n, SIZE))
            out[i] = v[np.arange(n), c, :4].sum(0)
        return out

    def paths(self, i, b):
        n = len(self.book.cluster)
        v, x, y, s, r = self.setup(i)
        perm = np.random.default_rng(SEED).permutation(n)
        d = [Bursts.make(*bids(k, y, s, r)).tally(n, budget(n, b)) for k in (x, x[perm])]
        d.append(d[0][perm])
        check(all(level.sum() == budget(n, b) for level in d))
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
            if i == old(i) and b % 32 == 0:
                b = b // 32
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
            check(y[6] * n == budget(n, b))
            output.append(
                dict(
                    stage=stage,
                    role=role,
                    allocation=k,
                    allowance=b,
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


def reallocate(study, i, b, w, counts, old):
    n = len(study.book.cluster)
    v, initial, later, s, r = study.setup(i)
    perm = np.random.default_rng(SEED).permutation(n)
    budgets = budget(counts[:, 0].astype(int), b)
    hist = np.broadcast_to(np.eye(9), (n, 9, 9))
    values = np.concatenate((v, hist), axis=-1)
    pair = []
    for j, key in enumerate((initial, initial[perm])):
        y, d = bids(key, later, s, r)
        real, val, bill, change = run_queue(y, d, study.book.cluster, w, budgets, values)
        check(np.array_equal(bill, budgets))
        check(np.allclose(val[0, : len(FIELDS)], old[j].sum(0), rtol=0, atol=1e-8))
        check(np.array_equal(val[:, len(FIELDS) :] @ np.arange(9), bill))
        pair.append((val[:, :4].copy(), bill))
        if j == 0:
            check(np.allclose(v[np.arange(n), real[perm]].sum(0), old[2].sum(0), rtol=0, atol=1e-8))
            by_article = np.zeros((w.shape[1], 9, 4))
            np.add.at(by_article, study.book.cluster, v[:, :, :4])
            h = val[:, len(FIELDS) :]
            expected = uniform_mean(h, by_article, w, counts[:, 0])
            distribution = h[0].copy()
            movement = 100 * (change[1:] / counts[1:, 0]).mean()
    return pair, expected, distribution, movement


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
        if role.startswith(("tolerant_", "strict_")) or role == "primary":
            for label in NAMESP:
                k = CAT.index((label, *CAT[i][1:]))
                if k != i:
                    if (k, b) not in evidence:
                        v = study.paths(k, b)
                        evidence[k, b] = reallocate(study, k, b, w, counts, v)
                    body += extra(body[0], "same_" + label, actual, evidence[k, b][0][0][0], counts)
            k = CAT.index((CAT[i][0], "incumbent", *CAT[i][2:]))
            if k != i:
                if (k, b) not in evidence:
                    evidence[k, b] = reallocate(study, k, b, w, counts, study.paths(k, b))
                body += extra(body[0], "return_only", actual, evidence[k, b][0][0][0], counts)
        out += body
        movement.append(
            dict(
                stage=stage,
                role=role,
                index=i,
                allowance=b,
                mean_changed_pct=change,
                **{"depth_" + str(k): int(t) for k, t in enumerate(d)},
                calls=int(bill[0]),
                opening=int(sum(d[1:])),
                repeat=int(bill[0] - sum(d[1:])),
            )
        )
    return out, movement

"""Train-only choice of a price profile. Score only the locked choices on transfer."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .guava import Bursts
from .guten import check
from .lychee import ARMS, BIDS, DECAY, LIMITS, MODES, OPEN, PRIMARY, PROFILE, SCALE, SIZE, bids
from .mango_grade import FIELDS, denominators
from .papaya_order import RULES, SEED

CATALOG = tuple(product(range(len(OPEN)), range(len(ARMS)), SCALE, DECAY))
check(len(CATALOG) == SIZE)


def details(i):
    o, h, scale, decay = CATALOG[i]
    mode, decoder, rule = OPEN[o]
    reader, u, v, t = ARMS[h]
    return dict(
        index=int(i),
        mode=mode,
        decoder=decoder,
        opening=rule,
        reader=reader,
        u=u,
        v=v,
        bonus=t / 2,
        scale=scale,
        decay=decay,
    )


def constants():
    main = CATALOG.index(PROFILE)
    out = {"main_" + str(b): (main, b) for b in LIMITS}
    o, h, s, r = PROFILE
    for name in BIDS:
        if name != PRIMARY[-1]:
            j = OPEN.index((*PRIMARY[:-1], name))
            out[name] = (CATALOG.index((j, h, s, r)), 48)
    for name in MODES[1:]:
        j = OPEN.index((name, *PRIMARY[1:]))
        out[name] = (CATALOG.index((j, h, s, r)), 48)
    for name, profile in [
        ("no_decay", (o, h, s, 1.0)),
        ("cap_two", (o, h, s, 0.0)),
        ("original", (o, 0, s, r)),
        ("low", (o, h, 0.25, r)),
        ("high", (o, h, 4.0, r)),
    ]:
        out[name] = (CATALOG.index(profile), 48)
    return out


def choose(limit, totals, ref):
    check(totals.shape == (SIZE, len(LIMITS), len(FIELDS)) and np.isfinite(totals).all())
    q = totals[:, :, :4] / denominators(limit)[:4]
    check((q >= -1e-10).all() and (q <= 1 + 1e-10).all())
    out = constants()
    seq = np.arange(SIZE)
    modes = np.array([OPEN[o][0] for o, *_ in CATALOG])
    for k, b in enumerate(LIMITS):
        for name in (*MODES, "overall", "strict"):
            pool = seq if name in ("overall", "strict") else seq[modes == name]
            xy = q[pool, k]
            loss = np.maximum(0, (ref - xy - (0 if name == "strict" else 0.01)).max(1))
            loss[loss < 1e-12] = 0
            rank = np.lexsort((pool, -xy[:, 0], loss))
            out[name + "_" + str(b)] = (int(pool[rank[0]]), b)
    return out


def selection(x):
    return {str(k): (int(i), int(b)) for k, (i, b) in zip(x["roles"], x["selected"], strict=True)}


def all_bills(table, values, budgets):
    """Telescoping only after the priority order has been determined."""
    i, k = table.question, table.step
    check(len(i) >= budgets.max() and (budgets > 0).all())
    i, k = i[: budgets.max()], k[: budgets.max()]
    delta = values[i, k + 1] - values[i, k]
    return values[:, 0].sum(0) + delta.cumsum(0)[budgets - 1]


@dataclass
class Study:
    book: object
    ledger: dict

    def setup(self, i):
        o, h, s, r = CATALOG[i]
        j = self.ledger["fallback"][o] // len(RULES)
        v = np.concatenate([self.book.fallback[j, :, None], self.book.pay[h]], axis=1)
        initial = self.ledger["first"][o]
        later = self.ledger["later"][h]
        return v, initial, later, s, r

    def totals(self):
        n = len(self.book.cluster)
        out = np.empty((SIZE, len(LIMITS), len(FIELDS)), "d")
        budget = n * np.array(LIMITS) // 64
        for i in range(SIZE):
            v, initial, later, s, r = self.setup(i)
            y, d = bids(initial, later, s, r)
            out[i] = all_bills(Bursts.make(y, d), v, budget)
        check((out[:, :, 6] == budget[None, :]).all())
        return out

    def paths(self, i, b):
        n = len(self.book.cluster)
        budget = n * b // 64
        v, initial, later, s, r = self.setup(i)
        perm = np.random.default_rng(SEED).permutation(n)
        counts = [
            Bursts.make(*bids(x, later, s, r)).tally(n, budget) for x in (initial, initial[perm])
        ]
        counts.append(counts[0][perm])
        check(all(a.sum() == budget for a in counts))
        return np.stack([self.book.aggregate(v[np.arange(n), a]) for a in counts])

    def record(self, selected, reference):
        totals = None
        if selected is None:
            totals = self.totals()
            selected = choose(self.book.limit, totals, reference)
        arr = np.stack([self.paths(i, b) for i, b in selected.values()])
        x = dict(
            limit=self.book.limit,
            roles=np.array(list(selected)),
            selected=np.array(list(selected.values())),
            values=arr,
        )
        if totals is not None:
            chosen = np.stack([totals[i, LIMITS.index(b)] for i, b in selected.values()])
            check(np.allclose(chosen, arr[:, 0].sum(1), rtol=0, atol=1e-8))
            x["totals"] = totals
        check((arr[:, :, :, 6].sum(2) == arr[:, :1, :, 6].sum(2)).all())
        return x

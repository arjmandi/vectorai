"""Independent evaluator. Every fixed and selected path returns an exact source position."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .mango import DECODERS, MODES
from .mango_grade import FIELDS, denominators
from .papaya import ARMS, allocate, verify
from .papaya_order import CAPS, EIGHTHS, ORDER, PRIMARY, PRIORITY, READER, RULES, SEED, SOURCES
from .quince_fixed import FREE

SHAPE = (len(ORDER), len(ARMS), len(CAPS), len(EIGHTHS))
TOTAL = int(np.prod(SHAPE))


def index(j, h, c, b):
    return int(np.ravel_multi_index((j, h, CAPS.index(c), EIGHTHS.index(b)), SHAPE))


def decode(i):
    j, h, c, b = map(int, np.unravel_index(i, SHAPE))
    return j, h, CAPS[c], EIGHTHS[b]


def info(i):
    j, h, c, b = decode(i)
    mode, location, decoder, rule = ORDER[j]
    r, u, v, t = ARMS[h]
    return dict(
        index=int(i),
        eighths=b,
        mode=mode,
        ordering=location,
        decoder=decoder,
        priority=rule,
        reader=r,
        u=u,
        v=v,
        tilt=t,
        cap=c,
    )


def positions():
    out = {f"main_{b}": index(PRIORITY, READER, 8, b) for b in EIGHTHS}
    for mode in MODES[1:]:
        j = ORDER.index((mode, *PRIMARY[1:]))
        out[mode] = index(j, READER, 8, 6)
    for rule in RULES:
        if rule != PRIMARY[-1]:
            j = ORDER.index((*PRIMARY[:-1], rule))
            out[rule] = index(j, READER, 8, 6)
    for c in CAPS[1:]:
        out["cap_" + str(c)] = index(PRIORITY, READER, c, 6)
    out["original"] = index(PRIORITY, 0, 8, 6)
    return out


def choose(scores, limit, ref):
    n = limit[:, 0].sum()
    check(scores.shape == (TOTAL, len(FIELDS)) and np.isfinite(scores).all())
    q = scores[:, :4] / denominators(limit)[:4]
    deficit = np.maximum(0, (ref - 0.01 - q).max(1))
    deficit[deficit <= 1e-12] = 0
    count = scores[:, 6]
    groups = np.arange(TOTAL).reshape(SHAPE)
    out = positions()
    for j, b in enumerate(EIGHTHS):
        active = groups[..., j].ravel()
        check((count[active] <= n * b // 8).all())
        for mode in (*MODES, "overall"):
            ix = (
                active
                if mode == "overall"
                else groups[np.array([t[0] == mode for t in ORDER]), :, :, j].ravel()
            )
            y = np.lexsort((ix, count[ix], -q[ix, 0], deficit[ix]))
            out[mode + "_" + str(b)] = int(ix[y[0]])
    return out


def metrics(f1, source, exact, group, units, layers, pairs):
    return np.stack(
        (
            f1,
            source,
            f1 * group["late"],
            f1 * group["hard"],
            exact,
            f1 * source,
            units,
            layers,
            pairs,
            units == 0,
            units > 1,
        ),
        axis=-1,
    ).astype("d")


@dataclass
class Study:
    limit: np.ndarray
    cluster: np.ndarray
    priority: np.ndarray
    depth: np.ndarray
    fallback: np.ndarray
    pay: np.ndarray

    @classmethod
    def load(cls, d, p, x, scored, group, cluster, limit):
        f, s, e = scored
        n = len(cluster)
        i = np.arange(n)
        z = np.zeros(n)
        fallback = []
        # Adjacent rules differ only in the order of service.
        for mode, origin, tag, rule in ORDER[:: len(RULES)]:
            check(rule == RULES[0])
            r = MODES.index(mode) * len(DECODERS) + DECODERS.index(tag)
            j = x["leader"][SOURCES.index(origin)]
            fallback.append(metrics(f[r, i, j], s[r, i, j], e[r, i, j], group, z, z, z))
        pay = []
        for h, (r, *_terms) in enumerate(ARMS):
            win = x["win"][h].T
            units = np.broadcast_to(np.arange(1, 9)[:, None], win.shape)
            charge = x["bill"][h].transpose(1, 0, 2)
            price = metrics(
                f[FREE + r, i, win],
                s[FREE + r, i, win],
                e[FREE + r, i, win],
                group,
                units,
                charge[:, :, 0],
                charge[:, :, 1],
            )
            pay.append(price.transpose(1, 0, 2))
        paid = np.stack(pay)
        check(
            paid.shape == (len(ARMS), n, 8, len(FIELDS))
            and (paid[:, :, :, 6] == np.arange(1, 9)).all()
        )
        check(np.array_equal(d["ids"].shape, (n, 8)) and n == limit[:, 0].sum())
        return cls(limit, cluster, x["priority"], p["depth"], np.stack(fallback), paid)

    def amounts(self, j, h, c, priority=None):
        n = len(self.cluster)
        route = self.priority[j] if priority is None else priority
        return allocate(route, np.minimum(c, self.depth[h]), n * np.array(EIGHTHS) // 8)

    def trial(self, j, h, counts):
        row = self.fallback[j // len(RULES)].copy()
        i = np.flatnonzero(counts)
        row[i] = self.pay[h, i, counts[i] - 1]
        check(np.array_equal(row[:, 6], counts))
        return row

    def aggregate(self, row):
        out = np.zeros((len(self.limit), len(FIELDS)), "d")
        np.add.at(out, self.cluster, row)
        return out

    def fixed(self):
        return np.stack([self.aggregate(v) for h in self.pay for v in h.transpose(1, 0, 2)])

    def totals(self):
        n = len(self.cluster)
        out = np.empty((*SHAPE, len(FIELDS)), "d")
        # Follow the same queue until each budget is exhausted. An incomplete
        # final question substitutes one paid prefix for a cheap reply.
        targets = n * np.array(EIGHTHS) // 8
        for j, order in enumerate(self.priority):
            base = self.fallback[j // len(RULES)]
            prior = base.sum(0)
            for h, depth in enumerate(self.depth):
                for ci, cap in enumerate(CAPS):
                    used = np.minimum(depth, cap)[order]
                    sums = np.r_[0, np.cumsum(used, dtype="i")]
                    at = np.searchsorted(sums, targets, side="right") - 1
                    full = self.pay[h, order, used - 1] - base[order]
                    prefix = np.vstack([np.zeros((1, len(FIELDS))), np.cumsum(full, axis=0)])
                    val = prior + prefix[at]
                    partial = (at < n) & (sums[at] < targets)
                    idx = order[at[partial]]
                    count = targets[partial] - sums[at[partial]]
                    val[partial] += self.pay[h, idx, count - 1] - base[idx]
                    out[j, h, ci] = val
        return out.reshape(TOTAL, len(FIELDS))

    def paths(self, i):
        j, h, c, b = decode(i)
        n = len(self.cluster)
        money = b * n // 8
        depth = np.minimum(c, self.depth[h])
        selected = EIGHTHS.index(b)
        order = self.priority[j]
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(n)
        counts = self.amounts(j, h, c)[selected]
        mixed = self.amounts(j, h, c, order[perm])[selected]
        verify(order, depth, money, counts)
        verify(order[perm], depth, money, mixed)
        check(counts.sum() == mixed.sum())
        return np.stack(
            [self.aggregate(self.trial(j, h, u)) for u in (counts, mixed, counts[perm])]
        )

    def record(self, selected, reference):
        sums = None
        if selected is None:
            sums = self.totals()
            selected = choose(sums, self.limit, reference)
        arr = np.stack([self.paths(i) for i in selected.values()])
        x = dict(
            limit=self.limit,
            roles=np.array(list(selected)),
            selected=np.array(list(selected.values())),
            values=arr,
            fixed=self.fixed(),
        )
        if sums is not None:
            check(np.allclose(sums[x["selected"]], arr[:, 0].sum(1), rtol=0, atol=1e-8))
            x["totals"] = sums
        check((arr[:, :, :, 6].sum(2) == arr[:, :1, :, 6].sum(2)).all())
        return x

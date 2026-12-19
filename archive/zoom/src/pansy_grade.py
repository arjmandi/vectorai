"""Separate accuracy of price forecasts from quality obtained after paying for reads."""

from dataclasses import dataclass

import numpy as np

from . import nectarine
from .guava import Bursts
from .guava_stats import paired
from .guten import check
from .lychee import MODES, bids
from .lychee_stats import extra
from .mango_grade import FIELDS, denominators
from .mint_grade import index, selection
from .nectarine import ENTRY, NAMESP, SIZE
from .nectarine_grade import Study as Earlier
from .nectarine_grade import budget, reallocate
from .pansy_fit import NAMES, TINY
from .pansy_rules import BUDGET, CAT, LABELS, MAIN, PRIMARY, TOTAL, details, old, schedule


def controls():
    chosen = {"primary": (PRIMARY, SIZE)}
    for b in BUDGET:
        if b != SIZE:
            chosen["primary_" + str(b)] = (PRIMARY, b)
    for i, rec in enumerate(CAT):
        diff = [k for k, x, y in zip(LABELS, rec, MAIN, strict=True) if x != y]
        if len(diff) == 1 and i not in (old(i), old(i, True)):
            chosen[diff[0] + "_" + str(i)] = (i, SIZE)
        if i in (old(i), old(i, True)):
            stem = "earlier" if i == old(i, True) else "raw"
            for b in BUDGET:
                chosen[f"{stem}_{rec[0]}_{b}"] = (i, b)
    return chosen


def choose(limit, totals, ref):
    check(totals.shape == (TOTAL, 4) and np.isfinite(totals).all())
    q = totals / denominators(limit)[:4]
    check((q >= -1e-10).all() and (q <= 1 + 1e-10).all())
    out = controls()
    ids = np.arange(TOTAL)
    pack = np.array([r[3] == "package" for r in CAT])
    sets = {"overall": ids, "package": ids[pack], "conventional": ids[~pack]}
    for label in NAMESP:
        sets[label] = ids[[r[0] == label for r in CAT]]
    for key, eps in (("tolerant", 0.01), ("strict", 0.0)):
        loss = np.maximum(0, (ref - q - eps).max(1))
        loss[loss < 1e-12] = 0
        for label, idx in sets.items():
            r = np.lexsort((idx, -q[idx, 0], loss[idx]))
            winner = int(idx[r[0]])
            for b in BUDGET if label == "overall" else (SIZE,):
                out[key + "_" + label + "_" + str(b)] = (winner, b)
    return out


@dataclass
class Study:
    base: object
    cube: np.ndarray
    streams: list

    @property
    def book(self):
        return self.base.book

    @classmethod
    def make(cls, earlier, cube, prior):
        prev = Earlier.make(earlier, prior)
        instance = cls(
            earlier, cube, [earlier.setup(index(a, ENTRY))[0] for a in range(len(NAMESP))]
        )
        for a, label in enumerate(NAMESP):
            k = nectarine.CAT.index((label, *nectarine.MAIN[1:]))
            i = next(i for i, t in enumerate(CAT) if t[0] == label)
            for key, control in (
                (old(i), earlier.setup(index(a, ENTRY))),
                (old(i, True), prev.setup(k)),
            ):
                check(
                    all(
                        np.array_equal(x, y)
                        for x, y in zip(instance.setup(key), control, strict=True)
                    )
                )
        return instance

    def setup(self, i):
        a, m, t, scale, h, s, r = schedule(i)
        return self.streams[a], self.cube[m, t] * scale, self.base.base.ledger["later"][h], s, r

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
        return Earlier.paths(self, i, b)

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
                a = schedule(i)[0]
                v = self.streams[a]
                earlier = np.stack(
                    [
                        self.book.aggregate(v[np.arange(len(v)), k])
                        for k in self.base.amounts(a, b // 32)
                    ]
                )
                check(np.array_equal(arr, earlier))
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
        actual, bill = pair[0]
        body = paired(stage, role, i, w, counts, panel, anchor, *pair)
        body += extra(body[0], "uniform", actual, expected, counts)
        alt = [("raw", old(i)), ("earlier", old(i, True)), ("primary", PRIMARY)]
        if role == "primary" or role.startswith(("tolerant_overall_", "strict_overall_")):
            alt.extend(
                (k, j)
                for k, (j, g) in decisions.items()
                if k.startswith(("tolerant_conventional_", "strict_conventional_")) and g == b
            )
        for name, j in alt:
            if j == i:
                continue
            other, bill2 = evidence[j, b][0][0]
            check(np.array_equal(bill, bill2))
            body += extra(body[0], name, actual, other, counts)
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


def losses(p, y):
    v = np.clip(p, TINY, 1 - TINY)
    return {"squared": (p - y) ** 2, "log": -y * np.log(v) - (1 - y) * np.log1p(-v)}


def calibration(stage, pred, data, w):
    y, right, group = data
    check(
        y.shape == (len(MODES), len(right)) and pred.shape == (len(MODES), len(NAMES), len(right))
    )
    check(group.shape == right.shape and np.all(w[0] == 1))
    out = []
    parts = []
    for m, mode in enumerate(MODES):
        for scope, use in (("all", np.ones_like(right, bool)), ("local", right)):
            size = np.bincount(group[use], minlength=w.shape[1])
            n = w @ size
            check(np.all(n > 0))
            for metric, loss in losses(pred[m], y[m]).items():
                by = np.stack([np.bincount(group[use], a[use], minlength=len(size)) for a in loss])
                parts.append(by)
                rates = w @ by.T / n[:, None]
                check(np.allclose(rates[0], loss[:, use].mean(1), rtol=0, atol=1e-12))
                for i, key in enumerate(NAMES):
                    for other in ("raw", "agreement", "constant_" + scope):
                        j = NAMES.index(other)
                        delta = rates[:, j] - rates[:, i]
                        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                        out.append(
                            dict(
                                stage=stage,
                                mode=mode,
                                scope=scope,
                                model=key,
                                metric=metric,
                                against=other,
                                n=int(n[0]),
                                truth=float(y[m, use].mean()),
                                predicted=float(pred[m, i, use].mean()),
                                error=rates[0, i],
                                rival=rates[0, j],
                                reduction=delta[0],
                                lo=lo,
                                hi=hi,
                                draws=len(w) - 1,
                            )
                        )
    return out, dict(losses=np.stack(parts), right=np.bincount(group[right], minlength=w.shape[1]))

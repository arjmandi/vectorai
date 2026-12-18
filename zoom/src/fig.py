"""Answer-key bounds for final decisions on a fixed, already paid route."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, vstack

from .guava import Bursts
from .guten import check
from .lychee import ARMS, MODES, OPEN, bids
from .lychee_grade import CATALOG
from .mango import DECODERS
from .mango_stats import DRAWS, SEED
from .quince_fixed import FREE

MENUS = ("skip", "paid", "same", "return", "seen", "all")
METRICS = ("f1", "source", "late", "hard")


def columns(f, s, group):
    return np.column_stack([f, s, f * group["late"], f * group["hard"]]).astype("d")


def price(who, gain, gap):
    """Minimum changed rows. A dual vector certifies the fractional lower cost."""
    n = len(gain)
    empty = dict(feasible=0, minimum=-1, lp=-1.0, bound=-1.0, ip_bound=-1.0)
    z = np.zeros(4)
    if np.max(gap) <= 1e-10:
        return dict(feasible=1, minimum=0, lp=0.0, bound=0.0, ip_bound=0.0), [], z
    if n == 0:
        return empty, [], z
    check(gain.shape == (n, 4) and len(who) == n)
    _, r = np.unique(who, return_inverse=True)
    b = np.ones(n)
    bound = csc_matrix((b, (r, np.arange(n))), shape=(r.max() + 1, n))
    a = vstack([-csc_matrix(gain.T), bound], format="csc")
    rhs = np.r_[-gap, np.ones(bound.shape[0])]
    lp = linprog(b, A_ub=a, b_ub=rhs, bounds=(0, None), method="highs")
    if lp.status == 2:
        return empty, [], z
    check(lp.success)
    y = np.maximum(0, -lp.ineqlin.marginals[:4])
    v = np.zeros(bound.shape[0])
    np.maximum.at(v, r, gain @ y - 1)
    dual = float(y @ gap - v.sum())
    check(abs(dual - lp.fun) < 1e-6)
    integer = milp(
        b,
        integrality=np.ones(n),
        constraints=LinearConstraint(a, -np.inf, rhs),
        bounds=Bounds(0, 1),
        options={"mip_rel_gap": 0.0},
    )
    if integer.status == 2:
        return dict(empty, lp=lp.fun, bound=dual), [], y
    check(integer.success)
    keep = np.flatnonzero(integer.x > 0.5)
    check(abs(len(keep) - integer.fun) < 1e-8 and len(np.unique(who[keep])) == len(keep))
    check((gain[keep].sum(0) >= gap - 1e-9).all() and dual <= len(keep) + 1e-8)
    ip_bound = float(integer.mip_dual_bound)
    check(abs(ip_bound - len(keep)) < 1e-8)
    return dict(feasible=1, minimum=len(keep), lp=lp.fun, bound=dual, ip_bound=ip_bound), keep, y


@dataclass
class Record:
    depth: np.ndarray
    delivered: np.ndarray
    other: np.ndarray
    pay: np.ndarray
    chosen: np.ndarray
    source: np.ndarray
    fallback: np.ndarray
    bought: np.ndarray
    group: dict
    owner: np.ndarray
    limit: np.ndarray

    @classmethod
    def make(cls, index, units, observed, data, x, scores, group, owner, limit):
        o, h, s, r = CATALOG[index]
        reader, *_ = ARMS[h]
        n = len(owner)
        i = np.arange(n)
        y, d = bids(data["first"][o], data["later"][h], s, r)
        depth = Bursts.make(y, d).tally(n, n * units // 64)
        bought = np.argsort(x["order"][h], axis=1) < depth[:, None]
        mode, decoder, _ = OPEN[o]
        free = MODES.index(mode) * len(DECODERS) + DECODERS.index(decoder)
        rank = x["leader"][0]
        win = np.where(depth == 0, rank, x["win"][h, i, depth - 1])
        check((bought[i, win] | (depth == 0)).all() and (bought.sum(1) == depth).all())
        f, g, _ = scores
        source = np.asarray(g[0], bool)
        check(np.all(source == g))
        fallback = np.where(np.arange(8) == rank[:, None], f[free], -1)
        other = f[:FREE].max(0)
        pay = np.where(bought, f[FREE + reader], -1.0)
        current = np.where(depth == 0, fallback[i, rank], pay[i, win])
        delivered = columns(current, source[i, win], group)
        actual = np.zeros_like(observed[:, :4])
        np.add.at(actual, owner, delivered)
        check(np.allclose(actual, observed[:, :4], atol=1e-9, rtol=0))
        check((observed[:, 6] == np.bincount(owner, weights=depth, minlength=len(limit))).all())
        return cls(depth, delivered, other, pay, win, source, fallback, bought, group, owner, limit)

    def options(self, name):
        check(name in MENUS)
        at = np.arange(8) == self.chosen[:, None]
        if name in MENUS[:3]:
            yes = {"skip": self.depth == 0, "paid": self.depth > 0, "same": self.depth >= 0}[name]
            return np.where(at & yes[:, None], self.other, -1.0)
        r = np.maximum(self.pay, self.fallback)
        if name == "return":
            return r
        available = (at | self.bought) if name == "seen" else np.ones_like(at)
        return np.maximum(r, np.where(available, self.other, -1.0))

    def menu(self, name):
        f = self.options(name)
        best = np.maximum(f.max(1), self.delivered[:, 0])
        which = []
        gain = []
        for status in (0, 1):
            choice = np.where(self.source == status, f, -1.0).max(1)
            y = columns(choice, np.full(len(f), status), self.group) - self.delivered
            i = np.flatnonzero((choice >= 0) & (y[:, :2] > 1e-12).any(1))
            which.append(i)
            gain.append(y[i])
        return best, np.concatenate(which), np.concatenate(gain)

    def evaluate(self, ref):
        out = []
        paired = []
        g = len(self.limit)
        w = np.random.default_rng(SEED).multinomial(g, np.full(g, 1 / g), DRAWS + 1).astype("d")
        w[0] = 1
        size = (w @ self.limit)[:, [0, 0, 1, 2]]
        denom = size[0]
        value = self.delivered.sum(0)
        for name in MENUS:
            f, who, gains = self.menu(name)
            col = columns(f, self.delivered[:, 1], self.group)
            delta = np.zeros((g, 4))
            np.add.at(delta, self.owner, col - self.delivered)
            diff = 100 * (w @ delta) / np.where(size > 0, size, np.nan)
            for k in (0, 2, 3):
                valid = diff[1:, k][np.isfinite(diff[1:, k])]
                lo, hi = np.quantile(valid, [0.025, 0.975])
                paired.append(
                    dict(
                        menu=name,
                        metric=METRICS[k],
                        n=int(denom[k]),
                        initial=100 * value[k] / denom[k],
                        ceiling=100 * col[:, k].sum() / denom[k],
                        gain=diff[0, k],
                        lo=lo,
                        hi=hi,
                        draws=DRAWS,
                        defined=len(valid),
                        seed=SEED,
                    )
                )
            for eps in (0, 0.01):
                gap = ref - eps * denom - value
                quality, keep, y = price(who, gains, gap)
                inc = gains[keep].sum(0)
                final = (value + inc) / denom
                out.append(
                    dict(
                        menu=name,
                        tolerance=eps,
                        offers=len(gains),
                        choices=len(np.unique(who)),
                        **quality,
                        **{"dual_" + k: z for k, z in zip(METRICS, y, strict=True)},
                        **{
                            k: (z if quality["feasible"] else -1.0)
                            for k, z in zip(METRICS, final, strict=True)
                        },
                    )
                )
        return out, paired

    def parts(self):
        rows = []
        source = self.source
        for kind, g in {"all": self.depth >= 0, **self.group}.items():
            for j, label in enumerate(("skip", "once", "again")):
                x = (np.minimum(self.depth, 2) == j) & g
                reach = source[x]
                values = self.delivered[x]
                rows.append(
                    dict(
                        group=kind,
                        depth=label,
                        n=int(x.sum()),
                        bill=int(self.depth[x].sum()),
                        has_source=int(reach.sum()),
                        paid_source=int((reach & self.bought[x]).sum()),
                        right=int(values[:, 1].sum()),
                        f1_total=values[:, 0].sum(),
                        supported_total=values[:, 0] @ values[:, 1],
                        perfect=int((values[:, 0] == 1).sum()),
                    )
                )
        return rows

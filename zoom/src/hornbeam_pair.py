"""Whole-article paired inference at the frozen reading budgets."""

from dataclasses import dataclass

import numpy as np

from .hornbeam import DEPTHS, DIRECT, EARLY, LATE, MENU, PRIMARY, RATES, SEED, key
from .linden_work import affordable, interval
from .rowan import check

SCORES = ("f1", "source")
PRICES = ("mac", "padded_mac")
DRAWS = 10000


@dataclass(frozen=True)
class Panel:
    names: tuple
    rights: tuple
    costs: np.ndarray
    metrics: np.ndarray
    groups: np.ndarray
    sizes: np.ndarray

    @classmethod
    def from_rows(cls, rates, articles):
        names = tuple(r["arm"] for r in rates)
        rights = tuple(r["rights"] for r in rates)
        check(len(names) == len(set(names)))
        cost = np.array([[int(r[k]) for k in PRICES] for r in rates], np.int64)
        metrics = np.array([[float(r[k]) for k in SCORES] for r in rates])
        lookup = {k: i for i, k in enumerate(names)}
        cells = np.full((48, len(names), 2), np.nan)
        sizes = np.zeros(48, np.int64)
        for r in articles:
            k = lookup[r["arm"]]
            j = int(r["article"])
            n = int(r["n"])
            check(0 <= j < 48 and n > 0 and sizes[j] in (0, n))
            check(np.isnan(cells[j, k]).all())
            sizes[j] = n
            cells[j, k] = [float(r[t]) for t in SCORES]
        check((cost > 0).all() and (cost[:, 1] >= cost[:, 0]).all())
        check((sizes > 0).all() and sizes.sum() == 1024)
        check((cells >= 0).all() and (cells <= sizes[:, None, None] + 1.0e-10).all())
        check(np.allclose(cells.sum(0) / 1024, metrics, rtol=0, atol=1.0e-10))
        return cls(names, rights, cost, metrics, cells, sizes)

    def simulate(self, draws=DRAWS):
        rng = np.random.default_rng(SEED)
        a = np.vstack((np.ones(48), rng.multinomial(48, np.full(48, 1 / 48), size=draws)))
        n = a @ self.sizes
        y = (a @ self.groups.reshape(48, -1)).reshape(1 + draws, len(self.names), 2)
        y *= 100 / n[:, None, None]
        check(np.allclose(y[0], 100 * self.metrics))
        return y


def strongest(y, indices):
    """Keep the peak memory independent of how many earlier methods we compare."""
    j, *others = indices
    a = y[:, j].copy()
    for k in others:
        np.maximum(a, y[:, k], out=a)
    return a


def records(panel, y, me, indices, head):
    ix = tuple(sorted(set(indices)))
    check(len(ix) > 0)
    z = strongest(y, ix)
    diff = y[:, me] - z
    top = np.array(ix)[y[0, list(ix)].argmax(0)]
    check(np.array_equal(z[0], y[0, top, [0, 1]]))
    for j, k in enumerate((*SCORES, "both")):
        m = j if j < 2 else diff[0].argmin()
        value = diff[:, m] if j < 2 else diff.min(1)
        win = top[m]
        yield dict(
            **head,
            methods=len(ix),
            metric=k,
            binding=SCORES[m],
            best=panel.names[win],
            mine=y[0, me, m],
            rival=z[0, m],
            **interval(value),
            pass_zero=int((value[1:] >= -1.0e-10).sum()),
            pass_one=int((value[1:] >= -1 - 1.0e-10).sum()),
            mac_ratio=panel.costs[me, 0] / panel.costs[win, 0],
            padded_ratio=panel.costs[me, 1] / panel.costs[win, 1],
        )


def comparison(panel, selections):
    lookup = {k: i for i, k in enumerate(panel.names)}
    check(len(lookup) == 388 and len(selections) == 8)
    historical = np.array([v in ("book", "common", "extra") for v in panel.rights])
    check(historical.sum() == 318)
    allowed = historical & (np.asarray(panel.rights) != "extra")
    direct = np.array([v == "direct" for v in panel.rights])
    check(allowed.sum() == 278 and direct.sum() == 40)
    sel = {(x["period"], float(x["rate"]), x["family"]): x for x in selections}
    y = panel.simulate()
    original = lookup["poplar_original_full_1.0_omit"]
    adapted = lookup["poplar_adapted_full_1.0_omit"]
    check(np.array_equal(panel.costs[original], panel.costs[adapted]))
    for rate in RATES:
        same = [lookup[key(d, rate, m)] for d in DEPTHS for m in DIRECT]
        base = lookup[f"poplar_adapted_heat_{rate}_both"]
        focused = [lookup[key(d, rate, m)] for d in DEPTHS for m in PRIMARY]
        free = [lookup[key(d, r, m)] for d, r, m in MENU if m in PRIMARY]
        for period, depths in (("early", EARLY), ("late", LATE)):
            r = sel[period, rate, "harmonic"]
            q = sel[period, rate, "direct"]
            depth = int(r["depth"])
            check(depth in depths and int(q["depth"]) in depths)
            me = lookup[r["arm"]]
            mycost = panel.costs[me]
            both = affordable(panel.costs, mycost, "both")
            historical_fit = np.flatnonzero(allowed & both)
            controls = dict(
                chosen_direct=[lookup[q["arm"]]],
                original=[original],
                adapted=[adapted],
                full_envelope=[original, adapted],
                unchanged=[base],
                **{m: [lookup[key(depth, rate, m)]] for m in (*DIRECT, "fresh")},
                all_depths=same + [base],
                early_direct=[lookup[key(d, rate, m)] for d in EARLY for m in DIRECT] + [base],
                late_direct=[lookup[key(d, rate, m)] for d in LATE for m in DIRECT] + [base],
                registered=sorted(set([*same, base, *historical_fit])),
                previous_eligible=historical_fit,
                previous_all=np.flatnonzero(historical),
                best_family_rate=focused,
                best_family_all=free,
            )
            for case in ("active", "padded", "both"):
                can = affordable(panel.costs, mycost, case)
                controls["budget_" + case] = np.flatnonzero((allowed | direct) & can)
            for k, ix in controls.items():
                head = dict(
                    period=period,
                    rate=rate,
                    arm=r["arm"],
                    control=k,
                    primary=int(k == "registered" and period == "early" and rate == 0.25),
                    draws=DRAWS,
                    seed=SEED,
                )
                yield from records(panel, y, me, ix, head)

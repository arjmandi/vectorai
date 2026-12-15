"""How many more checks warrant expanding an evidence list?"""

import json
import sys
import time

import numpy as np

from src.data import OUT
from src.read import LENGTH
from src.suggestions import complete
from src.supplement import agenda, continue_reading

from .common import Trial, bootstrap, hull, write
from .suggestions import BASE

CONFIG = OUT / "supplement.json"
SIGNALS = ("risk", "gap", "spill", "extra")
THRESHOLDS = np.unique(np.r_[0, np.geomspace(1e-8, 1, 65), np.linspace(0.01, 1, 45)])
DEPTHS = (3, 5)


class Replays:
    def __init__(self, t):
        self.t = t
        w, n, y = complete(t.p, t.o, BASE)
        self.n = n
        self.x = t.p.astype("d") + y
        self.full = np.argsort(-self.x, axis=1, kind="stable")
        self.price = t.o[:, :, LENGTH].cumsum(1)
        self.hit = self.cover(self.full)
        self.length = m = t.p.shape[1]
        mass = np.exp(self.x - self.x.max(1, keepdims=True))
        self.mass = mass / mass.sum(1, keepdims=True)
        self.opt = np.take_along_axis(self.mass, self.full, axis=1).cumsum(1)
        self.signals = {k: np.full(t.p.shape, np.inf) for k in SIGNALS}
        self.orders = {k: np.zeros((*t.p.shape, m), int) for k in ("robust", "direct")}
        for j in range(1, m + 1):
            idx = np.flatnonzero(n <= j)
            if not len(idx):
                continue
            plan = agenda(t.p[idx].astype("d"), y[idx, :j], BASE["limit"])
            for tag in SIGNALS:
                self.signals[tag][idx, j - 1] = n[idx] - j if tag == "extra" else getattr(plan, tag)
            self.orders["robust"][idx, j - 1, :] = plan.order
            self.orders["direct"][idx, j - 1, :] = plan.conditional
            assert np.array_equal(w[idx], plan.order[:, 0])
            assert np.array_equal(w[idx], plan.conditional[:, 0])
        self.labels = {
            tag: np.take_along_axis(np.broadcast_to(t.hit[:, None, :], arr.shape), arr, 2).cumsum(2)
            for tag, arr in self.orders.items()
        }

    def cover(self, order):
        return np.take_along_axis(self.t.hit, order, axis=1).cumsum(1)

    def simulate(self, rule):
        m = self.length
        signal = rule["signal"]
        cut = rule["threshold"]
        if signal == "extra":
            col = np.minimum(self.n + int(cut), m) - 1
        else:
            yes = self.signals[signal] <= cut + 1.0e-13
            yes[:, -1] = True
            col = yes.argmax(1)
        row = self.t.i
        tag = rule["ordering"]
        a = self.labels[tag][row, col]
        return col, self.orders[tag][row, col], a

    def trace(self, group):
        rows = []
        for signal in SIGNALS:
            vals = range(self.length) if signal == "extra" else THRESHOLDS
            for tag in ("robust", "direct"):
                for cut in vals:
                    rule = dict(signal=signal, ordering=tag, threshold=cut)
                    col, _, found = self.simulate(rule)
                    delta = (found - self.hit).mean(0)
                    rows.append(
                        dict(
                            group=group,
                            **rule,
                            reads=float(col.mean() + 1),
                            tokens=self.price[self.t.i, col].mean(),
                            recall3=found[:, 2].mean(),
                            recall5=found[:, 4].mean(),
                            gap3=delta[2],
                            gap5=delta[4],
                            utility=(found[:, 2] + found[:, 4]).mean() / 2,
                        )
                    )
        return rows


def select():
    x = Replays(Trial("check", 3072))
    rows = x.trace("check")
    winners = {}
    for signal in SIGNALS:
        for tag in ("robust", "direct"):
            for name, budget in (("primary", 0.0025), ("strict", 0), ("loose", 0.005)):
                eligible = [
                    r
                    for r in rows
                    if r["signal"] == signal
                    and r["ordering"] == tag
                    and min(r["gap3"], r["gap5"]) >= -budget
                ]
                if eligible:
                    choice = min(eligible, key=lambda a: (a["reads"], a["tokens"], -a["utility"]))
                    key = f"{signal}_{tag}_{name}"
                    winners[key] = {k: choice[k] for k in ("signal", "ordering", "threshold")}
                    if name == "primary":
                        print(key, choice["threshold"], round(choice["reads"], 3), flush=True)
    write("supplement_check", rows)
    CONFIG.write_text(json.dumps(winners, indent=2) + "\n")


def evaluate(split):
    t = Trial(split)
    x = Replays(t)
    curves = x.trace(split)
    write(f"supplement_{split}_curve", curves)
    winners = json.loads(CONFIG.read_bytes())
    rows, stat, compare = [], [], []
    controls = {}
    for tag in ("robust", "direct"):
        for k in range(x.length):
            rule = dict(signal="extra", ordering=tag, threshold=k)
            col, _, found = x.simulate(rule)
            controls[tag, k] = (col + 1, found[:, [2, 4]].mean(1))
    for label, rule in winners.items():
        col, order, a = x.simulate(rule)
        calls = np.zeros(t.p.shape, int)

        def verify(ids, j, calls=calls, t=t):
            calls[ids, j] += 1
            return t.o[ids, j]

        start = time.perf_counter_ns()
        actual, read, span, risk = continue_reading(t.p, verify, BASE, rule)
        elapsed = (time.perf_counter_ns() - start) / 1000 / len(a)
        assert np.array_equal(actual, order)
        assert np.array_equal(read, col + 1)
        assert np.array_equal(span, t.o[t.i, x.full[:, 0]])
        assert np.array_equal(calls, np.arange(x.length)[None, :] < read[:, None])
        candidate = np.take_along_axis(x.mass, order, axis=1).cumsum(1)
        loss = np.maximum(0, (x.opt - candidate)[:, [2, 4]].max(1))
        if rule["ordering"] == "robust":
            assert (loss <= risk + 1.0e-11).all()
        targets = (
            ("all", np.ones(len(t.p), bool)),
            ("late", t.hit[:, 3:].sum(1) > 0),
            ("miss", t.hit[t.i, x.full[:, 0]] == 0),
        )
        for name, idx in targets:
            z = t.i[idx]
            row = dict(
                policy=label,
                subset=name,
                n=len(z),
                reads=read[z].mean(),
                first=x.n[z].mean(),
                extra=(read - x.n)[z].mean(),
                tokens=x.price[z, col[z]].mean(),
                p95=np.quantile(read[z], 0.95),
                zero_extra=(read[z] == x.n[z]).mean(),
                hit1=a[z, 0].mean(),
                hit3=a[z, 2].mean(),
                hit5=a[z, 4].mean(),
                hit8=a[z, 7].mean(),
                max_loss=loss[z].max(),
                avg_loss=loss[z].mean(),
                loss_bound=risk[z].max() if rule["ordering"] == "robust" else "",
                us_per_replay=elapsed,
            )
            for k in DEPTHS:
                diff = a[z, k - 1] - x.hit[z, k - 1]
                mean, lower, upper = bootstrap(diff, t.cluster[z])
                stat.append(
                    dict(
                        policy=label,
                        subset=name,
                        k=k,
                        better=int((diff > 0).sum()),
                        worse=int((diff < 0).sum()),
                        difference=mean,
                        lo=lower,
                        hi=upper,
                        passes=lower > -0.01,
                        set_changes=int(
                            (np.sort(order[z, :k], axis=1) != np.sort(x.full[z, :k], axis=1))
                            .any(1)
                            .sum()
                        ),
                    )
                )
            rows.append(row)
            if name == "all" and label.endswith("_primary"):
                print(
                    split,
                    label,
                    *(round(row[k], 5) for k in ("reads", "tokens", "hit3", "hit5")),
                    flush=True,
                )
        pool = list(controls)
        _, i, j, p = hull(
            [controls[h][0].mean() for h in pool],
            [controls[h][1].mean() for h in pool],
            read.mean(),
        )
        ref = p * controls[pool[i]][1] + (1 - p) * controls[pool[j]][1]
        delta, lo, hi = bootstrap(a[:, [2, 4]].mean(1) - ref, t.cluster)
        compare.append(
            dict(
                policy=label,
                first=pool[i][0] + str(pool[i][1]),
                second=pool[j][0] + str(pool[j][1]),
                share=p,
                utility=a[:, [2, 4]].mean(),
                control=ref.mean(),
                difference=delta,
                lo=lo,
                hi=hi,
            )
        )
    write(f"supplement_{split}", rows)
    write(f"supplement_{split}_diff", stat)
    write(f"supplement_{split}_static", compare)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            evaluate(job)

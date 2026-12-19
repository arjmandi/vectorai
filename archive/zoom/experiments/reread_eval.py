"""Replay each novel with labels and paid measurements separated from the planner."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .common import bootstrap
from .hop_combined import data, saved
from .hop_data import titles
from .hop_eval import records
from .hop_policy import marked, sort, take
from .reread_fit import NET, Prior, forecast
from .reread_plan import CAPS, CONFIGS, CUTS, allocate, plan, purchase, simple

FIELDS = ("complete", "coverage", "objective", "hit1", "four", "tokens", "reads")
PRIMARY = 2


def label(task):
    return OUT / (task + "_reread_choice.json")


def outcomes(order, known):
    bits = np.bitwise_or.accumulate(take(known["hits"], order[:, :8]), axis=1)
    n = np.bitwise_count(bits[:, np.array(CUTS) - 1])
    need = known["needed"][:, None]
    return (n[:, -1] == need[:, 0]).astype(float), (n / need).mean(1), n[:, 0]


class Audit:
    def __init__(self, j, task, prior):
        self.prior = prior
        d = data(j, task, (NET,))
        self.x = d["x"]
        self.price = d[NET + "_tokens"].astype(int)
        self.n = len(self.x)
        self.j = j
        self.task = task
        self.pred = prior.encode(self.x)
        self.anchor = np.log(self.pred["odds"])
        self.logs = []
        self.details = []
        # The following arrays are private to the replay. Only response coordinates
        # requested by a paid mask enter the revised odds.
        self.scores = d[NET]
        self.truth = marked(*records(j, task), d["ids"], j)
        self.valid = self.truth["aligned"].copy()
        if task == "volume" and j == 37:
            self.valid[:] = False
        self.four = self.valid & (self.truth["hops"] == 4)
        self.local = prior.revise(self.x, self.scores, self.anchor, np.ones_like(self.price, bool))
        expected = saved(task, j)
        if not (
            np.array_equal(expected["ids"], d["ids"])
            and np.allclose(expected["large_local"], self.local)
        ):
            raise ValueError("Check replay of the released reviewer")
        self.heavy = expected["large_all"]

    def audit(self, rule, kind, mode, cap, readout, scores, paid, budget=-1, expected=-1):
        order = sort(scores)
        ok, coverage, hit = outcomes(order, self.truth)
        mid = self.valid
        work = int(self.price[paid].sum())
        if budget >= 0 and work > budget:
            raise ArithmeticError("Budget overrun")
        reads = paid.sum(1)

        def mean(v, mask):
            return float(v[mask].mean()) if mask.any() else np.nan

        method = f"{rule}_{mode}_{cap}_{readout}"
        self.logs.append(
            dict(
                method=method,
                rule=rule,
                kind=kind,
                mode=mode,
                cap=cap,
                readout=readout,
                book=self.j,
                n=self.n,
                aligned=mid.sum(),
                four_n=self.four.sum(),
                complete=mean(ok, mid),
                coverage=mean(coverage, mid),
                objective=mean(ok + 0.5 * coverage, mid),
                four=mean(ok, self.four),
                hit1=mean(hit, mid),
                tokens=work,
                full=int(self.price.sum()),
                reads=reads.sum(),
                free=int((reads == 0).sum()),
                quota=budget,
                forecast=expected,
            )
        )

    def run(self):
        full = np.ones_like(self.price, bool)
        self.audit("review", "reference", "full", 32, "local", self.local, full)
        self.audit("review", "reference", "full", 32, "all", self.heavy, full)
        self.audit("prior", "reference", "none", 0, "base", self.anchor, ~full)
        direct = simple(self.pred["odds"], self.price)
        checked = {}
        for name in [*direct, *CONFIGS]:
            start = time.perf_counter()
            if name in CONFIGS:
                channel, profile, goal = CONFIGS[name]
                model = forecast(self.pred, channel, profile)
                order, single = purchase(model, goal, self.price)
                options = ["batch", "sum"]
            else:
                channel = "local"
                goal = "both"
                model = forecast(self.pred, "local", "predicted")
                order, single = direct[name]
                options = ["batch", "simple"]
            if channel not in checked:
                # The per-candidate response is local. Compute it once for
                # counterfactual evaluation after ordering. No model in the
                # planner uses this table. Index it only at disclosed sites.
                checked[channel] = np.log(model.posterior(self.prior.observed(self.scores)))
            position = np.argsort(order, axis=1)

            def test(kind, mode, cap, paid, quota=-1, benefit=-1, rule=name, ch=channel):
                for label, result in [("local", self.local), ("model", checked[ch])]:
                    revised = np.where(paid, result, self.anchor)
                    self.audit(rule, kind, mode, cap, label, revised, paid, quota, benefit)

            for k in range(1, 33):
                test("fixed", "fixed", k, position < k)
            prep = time.perf_counter() - start
            for mode in options:
                t = time.perf_counter()
                gain = plan(model, goal, order, single, mode if mode != "simple" else "sum")
                plan_time = time.perf_counter() - t
                kind = "new" if name in CONFIGS else "control"
                for cap in CAPS:
                    t = time.perf_counter()
                    paid, budget = allocate(order, self.price, gain, cap)
                    cost = time.perf_counter() - t
                    from .reread_plan import LEVELS

                    predicted = gain[
                        np.arange(len(gain)), np.searchsorted(LEVELS, paid.sum(1))
                    ].mean()
                    self.details.append(
                        dict(
                            book=self.j,
                            rule=name,
                            mode=mode,
                            cap=cap,
                            n=self.n,
                            comparison=prep,
                            plan=plan_time,
                            solve=cost,
                        )
                    )
                    test(kind, mode, cap, paid, budget, predicted)
        return self.logs, self.details


def aggregate(table):
    by = ["method", "kind", "rule", "mode", "readout", "cap"]
    grouped = table.groupby(by)
    means = grouped[["complete", "coverage", "objective", "four", "hit1", "forecast"]].mean()
    total = grouped[["n", "aligned", "four_n", "tokens", "full", "reads", "free", "quota"]].sum()
    a = means.join(total)
    a["share"] = a.tokens / a.full
    a["books"] = grouped.complete.count()
    a["skips"] = a.free / a.n
    a["reads"] = a.reads / a.n
    a["tokens"] = a.tokens / a.n
    return a.reset_index()


def select(summary):
    targets = {}
    for cap in CAPS:
        a = summary[(summary.cap == cap) & summary.kind.isin(["new", "control"])]
        options = {
            "best": a,
            "proposed": a[(a.kind == "new") & (a["mode"] == "batch")],
            "posterior": a[(a.kind == "new") & (a["mode"] == "batch") & (a.readout == "model")],
            "simple": a[a["mode"] == "simple"],
            "single": a[a["mode"] == "sum"],
        }
        targets[str(cap)] = {
            k: d.sort_values(["objective", "share", "method"], ascending=[False, True, True])
            .iloc[0]
            .method
            for k, d in options.items()
        }
    return targets


def best_static(baseline, field, budget):
    # Upper concave hull sorted by charged tokens. Keep the highest score on ties.
    indices = baseline.sort_values(["tokens", field, "method"], ascending=[True, False, True])
    s = indices.drop_duplicates("tokens", keep="first")
    hull = []
    for _, v in s.iterrows():
        if hull and hull[-1][field] >= v[field]:
            continue
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (v[field] - b[field]) * (b.tokens - a.tokens) < (b[field] - a[field]) * (
                v.tokens - b.tokens
            ):
                break
            hull.pop()
        hull.append(v)
    i = int(np.searchsorted([v.tokens for v in hull], budget, side="right")) - 1
    if i < 0:
        raise ValueError("No feasible control")
    a = hull[i]
    if i == len(hull) - 1:
        return a.method, a.method, 1.0
    b = hull[i + 1]
    return a.method, b.method, float((b.tokens - budget) / (b.tokens - a.tokens))


def differences(table, summary, choices):
    valid = table[table.aligned > 0].copy()
    # Report paired per-book differences for language and equal-book time proxies.
    for field in ("tokens", "reads"):
        valid[field] = valid[field] / valid.n
    index = {k: v.set_index("book").sort_index()[list(FIELDS)] for k, v in valid.groupby("method")}
    arms = summary.set_index("method")
    fixed = summary[summary.kind.isin(["fixed", "reference"])]
    rows = []
    for cap in CAPS:
        chosen = choices[str(cap)]
        names = list(
            dict.fromkeys(
                [*chosen.values(), f"joint_batch_{cap}_model", f"joint_batch_{cap}_local"]
            )
        )
        for name in names:
            spec = arms.loc[name]
            competitors = [
                "review_full_32_local",
                "review_full_32_all",
                "prior_none_0_base",
                *chosen.values(),
            ]
            if spec.kind == "new":
                competitors += [
                    f"{spec.rule}_sum_{cap}_{spec.readout}",
                    f"fraction_batch_{cap}_{spec.readout}",
                    f"complete_batch_{cap}_{spec.readout}",
                    f"common_batch_{cap}_{spec.readout}",
                    f"rank_batch_{cap}_{spec.readout}",
                ]
            mixes = {}
            for key in ["complete", "objective"]:
                a, b, p = best_static(fixed, key, spec.tokens)
                mixes["fixed_" + key] = (a, b, p)
            for ref in dict.fromkeys([*competitors, *mixes]):
                if ref == name:
                    continue
                a, b, p = mixes.get(ref, (ref, ref, 1.0))
                y = p * index[a] + (1 - p) * index[b]
                for field in FIELDS:
                    k = index[name][field]
                    diff = (k - y[field]).dropna()
                    delta, lo, hi = bootstrap(
                        diff.to_numpy(), np.where(diff.index == 37, 35, diff.index), n=5000
                    )
                    rows.append(
                        dict(
                            method=name,
                            cap=cap,
                            control=ref,
                            field=field,
                            books=len(diff),
                            value=k.mean(),
                            baseline=y[field].mean(),
                            difference=delta,
                            lo=lo,
                            hi=hi,
                            left=a,
                            right=b,
                            prob=p,
                        )
                    )
    return pd.DataFrame(rows)


def run(task, part):
    prior = Prior(task)
    rows, steps = [], []
    ids = titles(part) if part != "pilot" else [16]
    for j in ids:
        t = time.perf_counter()
        values, times = Audit(j, task, prior).run()
        rows += values
        steps += times
        print(j, len(values), round(time.perf_counter() - t, 3), flush=True)
    tag = task + "_reread_" + part
    table = pd.DataFrame(rows)
    summary = aggregate(table)
    table.to_csv(RESULTS / (tag + "_books.csv"), index=False)
    summary.to_csv(RESULTS / (tag + ".csv"), index=False)
    pd.DataFrame(steps).to_csv(RESULTS / (tag + "_cost.csv"), index=False)
    if part == "val":
        label(task).write_text(json.dumps(select(summary), indent=2) + "\n")
    choices = select(summary) if part == "pilot" else json.loads(label(task).read_text())
    print(choices, flush=True)
    differences(table, summary, choices).to_csv(RESULTS / (tag + "_diff.csv"), index=False)


if __name__ == "__main__":
    run(*sys.argv[1:])

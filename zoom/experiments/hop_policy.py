"""Validation selection, cost, physical evidence and independent regret checks for novels."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.checklist import bounds, reveal_order, simulate
from src.data import OUT
from src.viewplan import mass, regret

from .common import bootstrap, hull, write
from .hop_combined import saved
from .hop_data import titles
from .hop_eval import Evidence, records

VIEWS = (1, 3, 5, 8)
CAPS = (np.inf, 4, 2, 1, 0.5, 0.25)
RISKS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)


def sort(x):
    return np.argsort(-x, axis=1, kind="stable")


def take(a, ids):
    return np.take_along_axis(a, ids, axis=1)


def marked(x, y, ids, j):
    meta = Evidence(x, y)
    # A four-bit mask per passage supports repeated valid addresses and co-located evidence.
    label = np.zeros_like(ids, "u1")
    for row, (idx, targets) in enumerate(zip(ids, y["target"], strict=True)):
        if len(targets) > 8:
            raise ValueError("Too many sources for this mask")
        mapping = {k: i for i, k in enumerate(idx)}
        for bit, address in enumerate(targets):
            for loc in y["aligned"][address]:
                if loc in mapping:
                    label[row, mapping[loc]] |= 1 << bit
    ref = meta.evaluate(ids)
    for k in VIEWS:
        union = np.bitwise_or.reduce(label[:, :k], axis=1)
        assert np.all(ref[k]["fraction"] == np.bitwise_count(union) / meta.needed)
    return dict(
        book=np.full(len(ids), j),
        hits=label,
        needed=meta.needed,
        words=meta.lengths[ids],
        aligned=meta.aligned,
        hops=meta.hops,
        distance=meta.distance,
    )


class Panel:
    def __init__(self, task, part, small=False):
        items = []
        for j in titles(part):
            if task == "volume" and j == 37:
                continue
            d = saved(task, j, small)
            x, y = records(j, task)
            d.update(marked(x, y, d["ids"], j))
            with np.load(path_local(task, j)) as a:
                assert np.array_equal(a["ids"], d["ids"])
                d["local"] = a["score"]
            items.append(d)
        whole = {k: np.concatenate([a[k] for a in items]) for k in items[0]}
        self.d = d = {k: a[whole["aligned"]] for k, a in whole.items()}
        self.ids, self.group = np.unique(d["book"], return_inverse=True)
        self.n = len(self.group)
        self.count = np.bincount(self.group)

    def inputs(self, name):
        d = self.d
        self.name = name
        self.anchor = "small_all" if name == "both" else "bare"
        self.model = "ettin" if name == "small" else "ettin400"
        self.response = name + "_bound"
        self.values = tuple(
            d[k] for k in [self.anchor, self.response + "_lo", self.response + "_hi", self.response]
        )
        self.terminal = d[self.model + "_tokens"]
        self.initial = d["ettin_tokens"].sum(1) if name == "both" else np.zeros(self.n)
        self.book = {}
        self.rows = []
        self.details = {}

    def aggregate(self, x):
        return np.bincount(self.group, weights=x) / self.count

    def assess(
        self, method, kind, order, paid, cap=np.inf, risk=-1, seconds=0, search=None, loss=None
    ):
        d = self.d
        joined = np.bitwise_or.accumulate(take(d["hits"], order[:, :8]), axis=1)
        counts = np.bitwise_count(joined[:, np.array(VIEWS) - 1])
        fraction = counts / d["needed"][:, None]
        complete = counts == d["needed"][:, None]
        reads = paid.sum(1)
        tokens = (paid * self.terminal).sum(1)
        if loss is None:
            loss = regret(mass(d[self.response]), order, VIEWS).max(1)
        main = dict(
            complete=complete[:, -1],
            coverage=fraction.mean(1),
            any=counts[:, -1] > 0,
            fraction=fraction[:, -1],
            words=take(d["words"], order[:, :8]).sum(1),
            **{f"complete_{k}": complete[:, i] for i, k in enumerate(VIEWS[:-1])},
            **{f"coverage_{k}": fraction[:, i] for i, k in enumerate(VIEWS[:-1])},
        )
        summary = {k: self.aggregate(v) for k, v in main.items()}
        summary.update(tokens=self.aggregate(tokens), reads=self.aggregate(reads))
        self.book[method] = summary
        if kind in ("reader", "cheap") or (
            kind in ("plan", "direct") and cap == np.inf and risk <= 0.05
        ):
            self.details[method] = dict(
                complete=complete[:, -1], coverage=fraction.mean(1), reads=reads, tokens=tokens
            )
        row = dict(
            family=self.name,
            method=method,
            kind=kind,
            cap=cap,
            risk=risk,
            books=len(self.ids),
            n=self.n,
            **{k: summary[k].mean() for k in main},
            pooled=complete[:, -1].mean(),
            reads=reads.mean(),
            p95=np.percentile(reads, 95),
            zero=np.mean(reads == 0),
            tokens=tokens.mean(),
            small_extra=self.initial.mean(),
            seconds=seconds,
            mean_loss=loss.mean(),
            max_loss=loss.max(),
            large_loss=np.mean(loss > 0.05),
            full_loss=regret(mass(d[self.response]), order, VIEWS).max(1).mean(),
            unresolved=int(search.fallback.sum()) if search is not None else -1,
            visits=int(search.visits.max()) if search is not None else -1,
        )
        self.rows.append(row)

    def controls(self):
        from src.novel_hops import rank, standard

        d = self.d
        verified = np.ones_like(d["ids"], bool)
        self.assess("anchor", "cheap", sort(d[self.anchor]), ~verified)
        if self.name != "both":
            self.assess("local", "cheap", sort(d["local"]), ~verified)
            self.assess("prior", "cheap", np.broadcast_to(np.arange(32), verified.shape), ~verified)
        for key in ("local", "all", "bound"):
            self.assess("trained_" + key, "reader", sort(d[self.name + "_" + key]), verified)
        q = d[self.model]
        self.assess("raw", "reader", sort(q), verified)
        base = d["local"] if self.name != "both" else d[self.anchor]
        self.assess("ranks", "reader", sort(-rank(q) - rank(base)), verified)
        for w in (0.25, 0.5, 1, 2, 4):
            self.assess(f"mix_{w}", "reader", sort(standard(q) + w * standard(base)), verified)
        for cap in CAPS:
            a, low, high, truth = self.values
            lo, hi, p = bounds(a, low, high, cap)
            corrected = mass(np.clip(truth, a - cap, a + cap))
            for kind in ("swing", "priority"):
                plan = reveal_order(lo, hi, p, VIEWS, kind)
                pos = np.argsort(plan, axis=1)
                for k in range(33):
                    paid = pos < k
                    ids = sort(np.where(paid, corrected, p))
                    self.assess(f"fixed_{kind}_{cap}_{k}", "fixed", ids, paid, cap)
            # Confidence uses only the inexpensive score and a gap in its first view.
            z = np.sort(a, axis=1)
            margin = z[:, -1] - z[:, -2]
            for gap in (0.25, 0.5, 1, 2, 3, 4, 6, 8):
                for k in (4, 8, 16, 32):
                    paid = (pos < k) & (margin[:, None] < gap)
                    ids = sort(np.where(paid, corrected, p))
                    self.assess(f"gap_{gap}_{cap}_{k}", "gap", ids, paid, cap)

    def plans(self):
        for cap in CAPS:
            for r in RISKS:
                for kind in (
                    ("dynamic", "swing", "challenge", "upper") if np.isinf(cap) else ("dynamic",)
                ):
                    for direct in (True, False):
                        start = time.perf_counter()
                        got, loss = simulate(self.values, VIEWS, cap, r, kind, direct)
                        elapsed = time.perf_counter() - start
                        tag = "direct" if direct else "plan"
                        label = f"{tag}_{kind}_{cap}_{r}"
                        self.assess(label, tag, got.order, got.paid, cap, r, elapsed, got, loss)

    def group_report(self):
        out = []
        for method, rows in self.details.items():
            for h in range(1, 5):
                mask = self.d["hops"] == h
                a = np.bincount(self.group[mask], minlength=len(self.ids))
                good = a > 0
                means = {}
                for name, x in rows.items():
                    num = np.bincount(self.group[mask], weights=x[mask], minlength=len(a))
                    means[name] = (num[good] / a[good]).mean()
                out.append(
                    dict(
                        family=self.name,
                        method=method,
                        hops=h,
                        n=mask.sum(),
                        books=good.sum(),
                        **means,
                    )
                )
        return out

    def paired(self, df, selection):
        stats = []
        fixed = df.loc[df.kind == "fixed"]
        main = [selection["selected"], "plan_dynamic_inf_0.05", "plan_dynamic_inf_0.0"]
        direct = "direct_dynamic_inf_0.05"
        for name in dict.fromkeys(main):
            x = self.book[name]
            u = df.loc[df.method == name].iloc[0].tokens
            _, i, j, p = hull(fixed.tokens.to_numpy(), fixed.complete.to_numpy(), u)
            a, b = fixed.iloc[i].method, fixed.iloc[j].method
            optimal = {k: p * self.book[a][k] + (1 - p) * self.book[b][k] for k in x}
            for rhs in dict.fromkeys(
                [
                    selection["reader"],
                    selection["cheap"],
                    "trained_bound",
                    "anchor",
                    direct,
                    selection["gap"],
                    "fixed_mix",
                ]
            ):
                if rhs == name:
                    continue
                y = self.book[rhs] if rhs != "fixed_mix" else optimal
                for field in ("complete", "coverage", "tokens", "reads"):
                    delta = x[field] - y[field]
                    v, lo, hi = bootstrap(delta, np.where(self.ids == 37, 35, self.ids), n=5000)
                    stats.append(
                        dict(
                            family=self.name,
                            method=name,
                            control=rhs,
                            metric=field,
                            score=x[field].mean(),
                            baseline=y[field].mean(),
                            diff=v,
                            lo=lo,
                            hi=hi,
                            fixed_a=a,
                            fixed_b=b,
                            p=p,
                        )
                    )
        return stats


def path_local(task, j):
    from .bridge_topics import root

    return root(task) / f"pred-local-{j}.npz"


def select(df):
    reader = df[df.kind == "reader"].sort_values(["complete", "coverage"], ascending=False).iloc[0]
    cheap = df[df.kind == "cheap"].sort_values(["complete", "coverage"], ascending=False).iloc[0]
    good = (df.complete >= max(reader.complete, cheap.complete) - 0.01) & (
        df.coverage >= reader.coverage - 0.01
    )
    out = {"reader": reader.method, "cheap": cheap.method}
    for key, kind in [
        ("selected", "plan"),
        ("direct", "direct"),
        ("gap", "gap"),
        ("fixed", "fixed"),
    ]:
        feasible = df.loc[(df.kind == kind) & good & (df.risk <= 0.05)]
        if len(feasible):
            out[key] = (
                feasible.sort_values(["tokens", "complete"], ascending=[True, False]).iloc[0].method
            )
        else:
            out[key] = reader.method
    out["zero_meets"] = bool(good.loc[cheap.name])
    return out


def run(task, part, small=False):
    tag = task + ("_check1" if small else "_check")
    out = OUT / (tag + ".json")
    choices = {} if part == "val" else json.loads(out.read_text())
    panel = Panel(task, part, small)
    all_rows, stats, groups, by_book = [], [], [], []
    for family in ("small",) if small else ("small", "large", "both"):
        panel.inputs(family)
        t0 = time.perf_counter()
        panel.controls()
        panel.plans()
        df = pd.DataFrame(panel.rows)
        if part == "val":
            choices[family] = select(df)
        opts = choices[family]
        keep = list(
            dict.fromkeys(
                [v for v in opts.values() if isinstance(v, str)]
                + [
                    "trained_bound",
                    "plan_dynamic_inf_0.05",
                    "direct_dynamic_inf_0.05",
                    "plan_dynamic_inf_0.0",
                    "anchor",
                ]
            )
        )
        print(task, part, family, round(time.perf_counter() - t0, 2), opts, flush=True)
        print(
            df.loc[
                df.method.isin(keep),
                ["method", "complete", "coverage", "reads", "tokens", "max_loss", "unresolved"],
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
        all_rows.extend(panel.rows)
        stats.extend(panel.paired(df, opts))
        groups.extend(panel.group_report())
        for name in keep:
            vals = panel.book[name]
            for i, j in enumerate(panel.ids):
                by_book.append(
                    dict(
                        family=family,
                        method=name,
                        book=j,
                        n=panel.count[i],
                        **{k: v[i] for k, v in vals.items()},
                    )
                )
    if part == "val":
        out.write_text(json.dumps(choices, indent=2) + "\n")
    prefix = tag + "_" + part
    write(prefix, all_rows)
    write(prefix + "_diff", stats)
    write(prefix + "_groups", groups)
    write(prefix + "_by_book", by_book)


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for split in sys.argv[2:]:
        assert split in ("val", "val1", "test", "test1")
        run(task, split.rstrip("1"), split.endswith("1"))

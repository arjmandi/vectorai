"""Choose sparse addressing schemes on separate training articles. No unbought replies at serving."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from src.paid_spans import DEPTH, WIDTH
from src.scan_budget import Prefix, allocation, predict, work

from .action_fit import Model
from .common import write
from .hard_batch import CHOICE, groups, route
from .scan_fit import BASE, learned
from .value_read import Calls

SAVE = BASE / "policy.json"
AMOUNTS = (1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
CAPS = (80, 96, 112, 128)
WEIGHTS = (0.0, 0.125, 0.5)


def name(method):
    return f"{method.kind}_{method.amount:g}_{method.source}_{method.steps}"


def designs():
    for k in range(1, 9):
        yield Prefix("fixed", k)
    for k in (0, 1, 2, 5):
        yield Prefix("gap", k)
        yield Prefix("buffer", k)
    for source in ("cal", "prior", "broad"):
        for t in (0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
            yield Prefix("mass", t, source)
        for t in (0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08):
            yield Prefix("price", t, source)
        for amount in AMOUNTS:
            yield Prefix("locations", amount, source)
            yield Prefix("tokens", amount, source)
    for steps in (1, 4, 32):
        for amount in AMOUNTS:
            yield Prefix("locations", amount, "cal", steps)


def prefix(a, blocks, method, coef):
    p, d, q = a["prior"], a["lengths"], a["question"]
    count = np.zeros(len(q), "i")
    for b in blocks:
        count[b] = method.get(p[b], d[b], q[b], coef)
    return count


class Panel:
    def __init__(self, split):
        self.c = c = Calls(split)
        self.blocks = groups(c.a, split)
        self.models = dict(single=Model("single"), **learned())
        self.base = json.loads(CHOICE.read_bytes())
        self.counts = {}
        self.banks = {}

    def spans(self, rule):
        if rule is None:
            return np.full(self.c.n, 8, "i")
        key = name(rule)
        if key not in self.counts:
            self.counts[key] = prefix(self.c.a, self.blocks, rule, self.models["coef"])
        return self.counts[key]

    def bank(self, kind):
        if kind in self.banks:
            return self.banks[kind]
        c = self.c
        rows = []
        for k in range(1, 9):
            count = np.full(c.n, k, "i")
            items = predict(c.a, count, kind, self.models)
            rows.append(items)
        self.banks[kind] = [np.stack(x, axis=0) for x in zip(*rows, strict=True)]
        return self.banks[kind]

    def offers(self, kind, count):
        return [v[count - 1, self.c.index] for v in self.bank(kind)]

    def session(self, table, gains_, cap, count):
        c = self.c
        order, top, cost, _ = table
        ids, _ = route(self.blocks, cost, gains_, cap)
        tasks = work(order, ids)
        raw = c.raw
        i, j = c.index[:, None], np.arange(8)[None, :]
        b = raw[i, j, np.maximum(0, tasks - 1)].astype("d")
        value = c.a["prior"] + 2 * c.a["head"][:, :, 2] + 1.5 * (b[:, :, 2] - 0.5 * b[:, :, 3])
        loc = np.where(tasks > 0, value, -np.inf)[i, order].argmax(1)
        chosen = np.where(ids > 0, order[c.index, loc], top)
        if np.any((chosen >= count) | (DEPTH[ids] > count)):
            raise ArithmeticError("Unobserved candidate")
        return chosen, WIDTH[ids], cost[c.index, ids], DEPTH[ids]


def metrics(p, count, session):
    idx, w, t, visits = session
    c = p.c
    em, f, hit, grounded = c.outcome(idx, w).T
    opened = np.arange(8)[None, :] < count[:, None]
    inside = np.sum(c.gold * opened, axis=1)
    amount = (c.a["lengths"] * opened).sum(1)
    return dict(
        n=c.n,
        em=em.mean(),
        f1=f.mean(),
        hit=hit.mean(),
        grounded=grounded.mean(),
        hard=f[c.hard].mean(),
        late=f[c.late].mean(),
        pointer=(w == 0).mean(),
        all_visible=inside.mean(),
        late_visible=inside[c.late].mean(),
        hard_visible=inside[c.hard].mean(),
        locations=count.mean(),
        scanned=amount.mean(),
        tokens=t.mean(),
        visits=visits.mean(),
    )


def key(rule, style, weight, cap):
    return f"{name(rule)}_{style}_{weight:g}_{cap}"


def validation():
    p = Panel("check")
    out = []
    methods = list(designs())
    for i, rule in enumerate(methods):
        count = p.spans(rule)
        for style in ("reuse", "fit"):
            table = p.offers(style, count)
            for weight in WEIGHTS:
                offer = allocation(table[3], count, weight)
                for cap in CAPS:
                    session = p.session(table, offer, cap, count)
                    row = dict(
                        name=key(rule, style, weight, cap),
                        **asdict(rule),
                        style=style,
                        weight=weight,
                        cap=cap,
                        **metrics(p, count, session),
                    )
                    out.append(row)
        if i % 10 == 0:
            print(i, rule, len(out), flush=True)
    write("scan_check", out)
    return pd.DataFrame(out), p.base


def select(data, single):
    chosen = {}
    plan = {}

    def append(label, v, passed=True):
        row = v.to_dict()
        chosen[label] = dict(**row, passed=bool(passed))
        plan[label] = {
            k: row[k] for k in ("kind", "amount", "source", "steps", "style", "weight", "cap")
        }

    for cap in CAPS:
        z = data[data.cap == cap]
        a = z[
            (z.kind == "fixed")
            & (z.amount == 8)
            & (z["style"] == "reuse")
            & (z.weight == single[str(cap)]["single"])
        ].iloc[0]
        append(f"prior_{cap}", a)
        if cap == 96:
            for k in range(1, 9):
                append(
                    f"limit_{k}",
                    z[
                        (z.kind == "fixed")
                        & (z.amount == k)
                        & (z["style"] == "reuse")
                        & (z.weight == a.weight)
                    ].iloc[0],
                )
            for k in (0, 5):
                append(
                    f"paper_{k}",
                    z[
                        (z.kind == "buffer")
                        & (z.amount == k)
                        & (z["style"] == "reuse")
                        & (z.weight == a.weight)
                    ].iloc[0],
                )
        filt = {
            "overall": z,
            "reuse": z[z["style"] == "reuse"],
            "fit": z[z["style"] == "fit"],
            "fixed": z[z.kind == "fixed"],
            "gap": z[z.kind.isin(["buffer", "gap"])],
            "mass": z[z.kind == "mass"],
            "priorlaw": z[(z.source != "cal") & z.kind.isin(["locations", "tokens", "price"])],
            "calibrated": z[
                (z.source == "cal") & z.kind.isin(["locations", "tokens", "price"]) & (z.steps == 0)
            ],
            "step": z[z.steps > 0],
            "reserve": z[z.hard >= a.hard - 0.02],
        }
        for band, u, v in (("primary", 0.0035, 0.0025), ("strict", 0.0, 0.0), ("one", 0.01, 0.01)):
            for label, t in filt.items():
                legal = t[(t.f1 >= a.f1 - u) & (t.hit >= a.hit - v)]
                if len(legal):
                    best = legal.sort_values(
                        ["scanned", "f1", "hit", "name"], ascending=[True, False, False, True]
                    ).iloc[0]
                else:
                    best = t.sort_values(
                        ["f1", "hit", "scanned", "name"], ascending=[False, False, True, True]
                    ).iloc[0]
                append(f"{label}_{band}_{cap}", best, len(legal))
    write("scan_chosen", [dict(tag=k, **v) for k, v in chosen.items()])
    SAVE.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    for label, v in chosen.items():
        if label.startswith("overall") or label.startswith("prior_") and label.endswith("_96"):
            print(
                label,
                v["name"],
                *[round(v[k], 5) for k in ("f1", "hit", "hard", "scanned")],
                flush=True,
            )


if __name__ == "__main__":
    select(*validation())

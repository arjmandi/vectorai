"""Fit and choose a policy for allocating unobserved address probes, with no view of their values."""

import json
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.data import RESULTS
from src.scan_budget import allocation, passages
from src.scan_return import Resume, facts, flow

from .common import write
from .scan_fit import BASE, COEF
from .scan_select import AMOUNTS, WEIGHTS, Panel, metrics
from .value_read import Calls

SAVE = BASE / "update.npz"
DECISION = BASE / "second.json"
CAPS = (96, 112, 128)
PLACED = ("local", "rich")
FIELDS = ("start", "model", "amount", "unit", "late", "steps")


def learn(x, base, j):
    n = len(x)

    def objective(c):
        extra = np.column_stack([x @ c, np.zeros(n)])
        score = base + extra
        total = (logsumexp(score, axis=1) - score[np.arange(n), j]).sum()
        err = flow(base, extra)
        err[np.arange(n), j] -= 1
        g = (x * err[:, :8, None]).sum((0, 1)) + 4 * c
        return float(total + 2 * c @ c), g

    model = minimize(
        objective,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1.0e-12),
    )
    if not model.success:
        raise ArithmeticError(model.message)
    return model.x, model.nit, float(model.fun) / n, float(abs(model.jac).max())


def train():
    c = Calls("tune")
    a = c.a
    p, d, q = a["prior"], a["lengths"], a["question"]
    coef = np.load(COEF)
    score = np.column_stack([passages(p, d, q) @ coef, np.zeros(c.n)])
    truth = np.where(c.gold.any(1), c.gold.argmax(1), 8)
    rows = []
    out = {"coef": coef}
    for size, kind in product((1, 2, 3), PLACED):
        t = facts(p, d, a["head"], size, kind == "rich")
        w, epochs, error, norm = learn(t, score, truth)
        out[f"{kind}_{size}"] = w
        rows.append(
            dict(
                start=size,
                kind=kind,
                n=c.n,
                columns=t.shape[2],
                epochs=epochs,
                error=error,
                gradient=norm,
            )
        )
    write("rescan_fit", rows)
    np.savez(SAVE, **out)


def options():
    for start in range(1, 4):
        for amount in AMOUNTS:
            if start >= amount:
                continue
            for kind in ("peak", "gap", "uniform"):
                yield Resume(start, kind, amount)
            for model, unit, late in product(
                ("prior", *PLACED), ("locations", "tokens"), (1, 2, 4, 8)
            ):
                yield Resume(start, model, amount, unit, late)


def identifier(rule, style, weight, cap):
    r = rule
    return f"{r.start}_{r.model}_{r.amount:g}_{r.unit}_{r.late}_{r.steps}_{style}_{weight:g}_{cap}"


def match(v):
    rule = Resume(**{k: v[k] for k in FIELDS})
    return identifier(rule, v["style"], v["weight"], v["cap"])


class Trial:
    def __init__(self, split):
        self.p = p = Panel(split)
        self.model = dict(np.load(SAVE))
        self.a = a = p.c.a
        self.length = a["lengths"]
        self.pilot = {}
        self.counts = {}

    def observe(self, r):
        key = (r.start, r.model, r.steps)
        if key not in self.pilot:
            a = self.a
            self.pilot[key] = r.predictions(
                a["prior"], self.length, a["question"], a["head"], self.model
            )
        return self.pilot[key]

    def count(self, r):
        if r not in self.counts:
            y = self.observe(r)
            count = np.zeros(self.p.c.n, "i")
            for b in self.p.blocks:
                count[b] = r.allocate(self.length[b], y[b])
            self.counts[r] = count
        return self.counts[r]


def check():
    trial = Trial("check")
    p = trial.p
    rows = []
    for j, r in enumerate(options()):
        count = trial.count(r)
        for style in ("reuse", "fit"):
            tab = p.offers(style, count)
            for w in WEIGHTS:
                offer = allocation(tab[3], count, w)
                for cap in CAPS:
                    session = p.session(tab, offer, cap, count)
                    stats = metrics(p, count, session)
                    # Rename the two fields to disambiguate a priority and a conditional score.
                    stats["late_f1"] = stats.pop("late")
                    rows.append(
                        dict(
                            name=identifier(r, style, w, cap),
                            **asdict(r),
                            style=style,
                            weight=w,
                            cap=cap,
                            **stats,
                        )
                    )
        if j % 20 == 0:
            print(j, r, flush=True)
    write("rescan_check", rows)
    return pd.DataFrame(rows)


def select(data):
    old = pd.read_csv(RESULTS / "scan_check_selected.csv").set_index("tag")
    codes = {}
    plan = {}

    def add(tag, row, passed):
        y = row.to_dict()
        codes[tag] = dict(**y, passed=bool(passed))
        plan[tag] = {k: y[k] for k in (*FIELDS, "style", "weight", "cap")}

    for cap in CAPS:
        ref = old.loc[f"prior_{cap}"]
        x = data[data.cap == cap].copy()
        x["balance"] = 0.5 * (x.f1 + x.late_f1)
        guided = x[x.model.isin(PLACED)]
        controls = {
            "adaptive": guided,
            "local": x[x.model == "local"],
            "rich": x[x.model == "rich"],
            "prior": x[x.model == "prior"],
            "gap": x[x.model.isin(["gap", "peak"])],
            "uniform": x[x.model == "uniform"],
        }
        for budget in (2.5, 3.0, 4.0):
            controls[f"amount{budget:g}"] = guided[
                (guided.amount == budget) & (guided.unit == "locations")
            ]
        for screen, q, h, rare in (
            ("primary", 0.0035, 0.0025, True),
            ("strict", 0, 0, True),
            ("one", 0.01, 0.01, True),
            ("open", 0.0035, 0.0025, False),
        ):
            for label, t in controls.items():
                legal = t[(t.f1 >= ref.f1 - q) & (t.hit >= ref.hit - h)]
                if rare:
                    legal = legal[
                        (legal.late_f1 >= ref.late - 0.02) & (legal.hard >= ref.hard - 0.02)
                    ]
                if len(legal):
                    top = legal.sort_values(
                        ["scanned", "f1", "hit", "name"], ascending=[True, False, False, True]
                    ).iloc[0]
                else:
                    top = (
                        t[t.locations < 6]
                        .sort_values(
                            ["balance", "f1", "scanned", "name"],
                            ascending=[False, False, True, True],
                        )
                        .iloc[0]
                    )
                tag = f"{label}_{screen}_{cap}"
                add(tag, top, len(legal))
                if label.startswith("adaptive") or label.startswith("amount"):
                    spec = dict(plan[tag], model="prior")
                    target = match(spec)
                    variant = t if label == "prior" else x
                    other = variant[variant.name == target].iloc[0]
                    add("blind_" + tag, other, True)
    write("rescan_selection", [dict(tag=k, **v) for k, v in codes.items()])
    DECISION.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    for tag, v in codes.items():
        if tag.startswith(("adaptive_primary", "prior_primary", "blind_adaptive_primary")):
            print(
                tag,
                v["passed"],
                v["name"],
                *[round(v[k], 5) for k in ("f1", "hit", "late_f1", "hard", "scanned")],
                flush=True,
            )


if __name__ == "__main__":
    train()
    select(check())

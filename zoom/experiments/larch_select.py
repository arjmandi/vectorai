"""Choose prices from held-out articles before opening the 60-book records."""

import json
import sys
from dataclasses import replace
from itertools import product

import numpy as np

from src.alder_read import acquire
from src.data import OUT, RESULTS
from src.guten import check
from src.larch import (
    FAMILIES,
    FEES,
    FIELDS,
    LOOKUP,
    MAX,
    RULES,
    SOURCES,
    WIDTHS,
    Planner,
    Rule,
    simulate,
    surface,
    train,
)
from src.sparse_budget import Budget
from src.velocity_store import check_seals

from .cedar_report import validate
from .cedar_select import GOAL, dataset, rank
from .larch_data import FILE, check_data
from .veto_views import arrays

DECISION = OUT / "larch-choice.json"


def training():
    check_seals(
        "LARCH-PLAN",
        "LARCH-VIEWS-PLAN",
        "LARCH-DATA-CODE",
        "LARCH-FOLDS",
        "LARCH-CORE",
        "ALDER-READ",
        "CEDAR-SELECT-CODE",
        "CEDAR-REPORT-CODE",
    )
    data = arrays(FILE)
    check_data(data)
    result = {}
    for j, key in enumerate(SOURCES):
        s, t = (data[z][:, j].reshape(-1, 32) for z in ("initial", "reply"))
        b = Budget(s, t, data["bill"].reshape(-1, 32))
        y = data["hits"][:, j].reshape(-1, 33, 3)[:, : MAX + 1].sum(2)
        result[key] = (b.s, b.t, y)
    return result


def callback(rule, layers, s, t, b, counts, rounds):
    log = np.zeros_like(s, dtype="i4")
    calls = []

    def pay(i, j):
        check(len(i) > 0 and i.shape == j.shape and not log[i, j].any())
        check(len(set(zip(i, j, strict=True))) == len(i))
        calls.append(len(i))
        log[i, j] = len(calls)
        return t[i, j]

    planner = Planner(rule, layers)
    actual = acquire(s, pay, planner)
    check(np.array_equal(log, actual.turns) and np.array_equal(actual.order, b.order))
    check(np.array_equal(actual.counts, counts) and np.array_equal(log.max(1), rounds))
    check(sum(calls) == counts.sum() and len(calls) == rounds.max())
    paid = np.arange(s.shape[1])[None, :] < counts[:, None]
    check(np.array_equal(paid, np.take_along_axis(log > 0, b.order, axis=1)))
    check(
        np.array_equal(np.where(paid, b.t, b.s), np.take_along_axis(actual.score, b.order, axis=1))
    )
    hidden = np.where(log > 0, t, np.nan)
    test = acquire(s, lambda i, j: hidden[i, j], planner)
    check(np.array_equal(actual.turns, test.turns) and np.array_equal(actual.score, test.score))


def record(p, n, r, b, hits, macs):
    ix = np.arange(len(n)), n
    h = hits[ix]
    x, y, z = h.sum(0).tolist()
    return dict(
        method=p.name,
        source=p.field.source,
        features=p.field.features,
        mode=p.field.mode,
        width=p.field.width,
        family=p.family,
        first=int(p.first),
        price=p.price,
        short=x,
        mid=y,
        long=z,
        hits=x + y + z,
        skips=int((n == 0).sum()),
        reads=int(n.sum()),
        rounds=int(r.sum()),
        tokens=int(b.cost[ix].sum()),
        macs=int(macs[ix].sum()),
    )


def choose(table):
    def winner(key="option", source="held", mode="balanced", width=None):
        rows = [
            r
            for r in table
            if r["family"] == key
            and r["source"] == source
            and r["mode"] == mode
            and (width is None or r["width"] == width)
        ]
        return LOOKUP[min(rows, key=rank)["method"]]

    selected = {family: winner(family) for family in FAMILIES}
    primary = selected["option"]
    field = primary.field
    selected["raw"] = winner(mode="raw")
    selected["same"] = winner(source="all")
    selected["matched_raw"] = replace(primary, field=replace(field, mode="raw"))
    selected["matched_same"] = replace(primary, field=replace(field, source="all"))
    selected["matched_space"] = replace(
        primary,
        field=replace(field, features="local" if field.features == "context" else "context"),
    )
    selected["matched_first"] = replace(primary, first=not primary.first)
    for key in FAMILIES[1:]:
        selected["matched_" + key] = replace(primary, family=key)
    for w in WIDTHS:
        selected[f"same_price_{w:g}"] = replace(primary, field=replace(field, width=w))
        selected[f"best_price_{w:g}"] = winner(width=w)
    return selected


def select():
    data = training()
    s, t, b, hits, macs = dataset("val")
    rows, log = [], []
    for field in FIELDS:
        layers, info = train(field, *data[field.source])
        log.extend(info)
        values = surface(field, layers, b.s, b.t)
        for family, first in product(FAMILIES, (False, True)):
            n, r = simulate(family, first, values)
            for j, price in enumerate(FEES):
                rule = Rule(field, family, first, price)
                check(RULES[len(rows)] == rule)
                v = record(rule, n[:, j], r[:, j], b, hits, macs)
                rows.append(dict(order=len(rows), pass_quality=int(v["hits"] >= GOAL), **v))
    check(len(rows) == len(RULES) == 10752)
    selected = choose(rows)
    checks = []
    for field in dict.fromkeys(p.field for p in selected.values()):
        layers, _ = train(field, *data[field.source])
        values = surface(field, layers, b.s, b.t)
        for p in dict.fromkeys(x for x in selected.values() if x.field == field):
            c, r = simulate(p.family, p.first, values)
            j = FEES.index(p.price)
            callback(p, layers, s, t, b, c[:, j], r[:, j])
            checks.append(p.name)
    for v in rows:
        v.update(
            selected=int(v["method"] in checks), primary=int(v["method"] == selected["option"].name)
        )
    names = {k: p.name for k, p in selected.items()}
    picks = {v["method"]: v for v in rows if v["selected"]}
    panel = [dict(role=k, **picks[name]) for k, name in names.items()]
    return rows, log, panel, dict(goal=GOAL, choices=names)


def choices():
    check_seals("LARCH-CHOICE", "LARCH-SELECT-CODE", "LARCH-VIEWS-PLAN", "LARCH-CORE")
    d = json.loads(DECISION.read_bytes())
    check(d["goal"] == GOAL and len(d["choices"]) == 25)
    return {k: LOOKUP[v] for k, v in d["choices"].items()}


def main(verify):
    check_seals("LARCH-SELECT-CODE")
    if verify:
        check_seals("LARCH-CHOICE")
    rows, diag, panel, decision = select()
    sets = {"validation": rows, "balance": diag, "choices": panel}
    if not verify:
        check(
            not DECISION.exists() and not any((RESULTS / f"larch_{k}.csv").exists() for k in sets)
        )
    for k, data in sets.items():
        validate("larch_" + k, data, verify)
    if not verify:
        with DECISION.open("x") as f:
            json.dump(decision, f, indent=2)
            f.write("\n")
    check(json.loads(DECISION.read_bytes()) == decision)
    print("verified", len(rows), len(panel), panel[0])


if __name__ == "__main__":
    check(sys.argv[1:] in (["select"], ["verify"]))
    main(sys.argv[1] == "verify")

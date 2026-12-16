"""Reconstruct the exact paid session, then add task labels and separate local diagnostics."""

import random
from collections import defaultdict
from dataclasses import asdict
from math import isclose, sqrt

import numpy as np

from .folio_handles import commit
from .folio_score import charges, check_trace, summarize
from .match_menu import chart
from .spine_law import Arithmetic, tri

QWEN = Arithmetic()


def budget(row, t, model=QWEN):
    """Dense projection and eligible attention multiply-adds. Padding belongs to the method."""
    if (
        row["heads"] != model.layers * model.kv
        or row["slots"] < row["useful"]
        or row["useful"] < 1
        or t < 1
    ):
        raise ValueError("Check work inventory")
    if row["mode"] == "normal":
        if row["stop"] != model.layers or row["tail"] != 0:
            raise ValueError("Incorrect depth")
        fixed = model.layers * (model.dense * t + model.pair * tri(t)) + model.hidden * model.vocab
        return fixed + t * row["slots"] * model.pair // model.kv
    # In the pilot only uniform heads are combined with partial continuation.
    k = int(row["kept"])
    if row["slots"] != k * row["heads"] or row["useful"] != row["slots"]:
        raise ValueError("Require the individual layer sizes for depth-dependent irregular plans")
    mode = "two_first" if row["mode"] == "two_far" else row["mode"]
    return model.charge(t, k, row["stop"], row["tail"], mode)


def verify(x, menu, seed, tails, count, options):
    plan = [dict(kind=type(t).__name__, plan=asdict(t)) for t in menu]
    meta = x["writer"]
    if (
        commit(plan) != commit(meta["config"])
        or seed != x["seed"]
        or count != meta["probes"]
        or commit(options) != commit(meta["options"])
        or commit(tails) != x["suffix"]
        or x["n"] != len(tails)
    ):
        raise ValueError("Changed panel or methods")
    by = check_trace(x)
    names = chart(menu)
    if set(by) != set(names):
        raise ValueError("Unexpected methods")
    rng = random.Random(seed)
    for i, tail in enumerate(tails):
        order = names.copy()
        rng.shuffle(order)
        for j, k in enumerate(order):
            row = by[k][i]
            if row["slot"] != j or row["n"] != len(tail):
                raise ValueError("Unplanned call or wrong input length")
    for tag in names:
        z = meta["methods"][tag]
        parts = z["stages"].split("|")
        if (
            len(parts) != len(set(parts))
            or z["name"] != tag
            or not isclose(z["kept"] * z["heads"], z["useful"])
            or z["groups"] < 36
            or z["fallbacks"] < 0
            or z["bytes"] < 1
        ):
            raise ArithmeticError("Invalid physical inventory")
    if "cold" in x and not (
        x["cold"] > 0
        and x["cold_base"] == by["native"][0]["seconds"]
        and x["cold_same"] in (0, 1)
        and 0 <= x["cold_drift"] < np.inf
    ):
        raise ValueError("Unmatched fresh request")
    return by


def articles(x, truth, index):
    by = check_trace(x)
    rec = summarize(x, truth, index)
    for row in rec:
        times = by[row["name"]]
        row.update(mac=sum(budget(row, t["n"]) for t in times))
    return rec


def overall(rows, calls):
    stats = charges(rows)
    physical = {}
    for t in stats:
        tag = t["name"]
        selected = [r for r in rows if r["name"] == tag]
        seq = [u["seconds"] for u in calls if u["name"] == tag]
        if len(seq) != t["n"] or not isclose(sum(seq), t["serve"]):
            raise ArithmeticError("Incorrect service total")
        physical[tag] = sum(r["mac"] for r in selected)
        extra = {k: sum(r[k] for r in selected) for k in ("slots", "useful", "groups", "fallbacks")}
        t.update(
            mac=physical[tag],
            **extra,
            median_ms=float(np.median(seq)) * 1000,
            p95_ms=float(np.quantile(seq, 0.95)) * 1000,
        )
    for t in stats:
        t["mac_ratio"] = physical["native"] / physical[t["name"]]
    return stats


def diagnostics(x):
    methods = x["writer"]["methods"]
    expected = set()
    for tag, v in methods.items():
        if tag in ("native", "blank"):
            continue
        if v["mode"] == "normal":
            expected.update((tag, k, "bank") for k in range(36))
        elif v["mode"] in ("state", "two", "slope", "copy"):
            expected.update((tag, k, "state") for k in range(v["stop"], 36))
    groups = defaultdict(list)
    for r in x["trace"]:
        key = (r["name"], r["layer"], r["kind"])
        if key not in expected:
            raise ValueError("Unexpected diagnostic")
        expected.remove(key)
        for t in ("error", "norm", "change", "power"):
            if t in ("change", "power") and r["kind"] == "state" and r[t] is None:
                continue
            if not 0 <= r[t] < np.inf:
                raise ArithmeticError("Missing or invalid squared error")
        groups[r["name"], r["kind"]].append(r)
    if expected:
        raise ValueError("An observation is missing")
    rows = []
    for (tag, kind), obs in groups.items():
        out = dict(article=x["article"], name=tag, kind=kind, layers=len(obs))
        for t in ("n", "norm", "error", "change", "power"):
            out[t] = sum(r[t] for r in obs) if obs[0][t] is not None else ""
        rows.append(out)
    return rows


def pooled(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["name"], r["kind"]].append(r)
    out = []
    for (name, kind), group in sorted(by.items()):

        def total(k, group=group):
            return sum(r[k] for r in group)

        n = total("n")
        d = sqrt(total("error") / total("norm"))
        e = sqrt(total("change") / total("power")) if kind == "bank" else ""
        out.append(dict(name=name, kind=kind, n=n, relative=d, rate=e))
    return out

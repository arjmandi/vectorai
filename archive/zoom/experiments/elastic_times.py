"""Independent charge and access audit. Compare time and quality only on serviced outputs."""

import json
import sys
from itertools import product

import numpy as np

from src.clause_data import read
from src.elastic import display
from src.marker_plan import panels
from src.opinion_buy import order

from .clean_times import load as prior_runs
from .common import write
from .elastic_grade import MAIN, computed, facts, inputs
from .elastic_live import JOBS, PACKED, VIEW, directory, jobs
from .hinge_grade import aggregate, decisions, draws, parts
from .hinge_order import read_orders
from .marker_fit import stored
from .marker_inputs import cache
from .marker_times import TOTAL

PAIRS = tuple(product(JOBS, VIEW))


def read_batch(stage, b, g, plans):
    root = directory(stage)
    setup = json.loads((root / "setup.json").read_bytes())
    grouped = order(b.text)
    if stage == "pilot":
        grouped = [grouped[0][:1]]
    n, k = plans["lower"].shape
    paid = len(plans["text"])
    work = {pair: [] for pair in PAIRS}
    carry = {}
    for name in JOBS:
        carry[name] = dict(
            p=np.full((n, k), np.nan),
            t=np.zeros((n, k), "i"),
            paid=np.zeros(paid, bool),
            visible=np.zeros(n * k, bool),
            screens={rule: np.zeros((3, n, k), bool) for rule in VIEW},
        )
    for i, (ids, schedule) in enumerate(zip(grouped, jobs(len(grouped)), strict=True)):
        with np.load(root / f"group_{i}.npz") as f:
            if not np.array_equal(f["ids"], ids) or f["schedule"].item() != json.dumps(schedule):
                raise ValueError("Request order mismatch")
            where = np.concatenate([np.arange(b.ptr[j], b.ptr[j + 1]) for j in ids])
            page = g[i]
            bill = json.loads(f["invoice"].item())
            if len(bill) != len(PAIRS):
                raise ValueError("Missing or repeated timing")
            for receipt, (reader, rule) in zip(
                bill, ((a, v) for a, cols in schedule for v in cols), strict=True
            ):
                if (
                    reader != receipt["reader"]
                    or rule != receipt["rule"]
                    or receipt["group"] != i
                    or receipt["n"] != len(ids)
                    or receipt["statements"] != len(ids) * k
                    or receipt["bytes"] < 1
                    or receipt["seconds"] <= 0
                ):
                    raise ArithmeticError("Missing source or display")
                if not np.isclose(
                    receipt["seconds"], receipt["base"] + receipt["view"] + receipt["emit"]
                ):
                    raise ArithmeticError("Time components differ")
                work[reader, rule].append(receipt)
                value = carry[reader]
                value["screens"][rule][:, where] = f[f"{reader}_view_{rule}"]
                if reader not in PACKED and reader != "none":
                    chosen = f[reader + "_paid"]
                    visible = f[reader + "_visible"]
                    if not np.array_equal(page.work.ready(chosen), visible):
                        raise ArithmeticError("Unpurchased marker")
                    if (
                        chosen.sum() != receipt["specialty"]
                        or visible.sum() != receipt["released"]
                        or plans["tokens"][page.slots[chosen]].sum() != receipt["specialty_tokens"]
                        or receipt["specialty_padded"] != 512 * chosen.sum()
                    ):
                        raise ArithmeticError("Incorrect token invoice")
                    if reader != "all" and chosen.sum() > len(chosen) // int(reader.split("_")[1]):
                        raise ArithmeticError("Group overdrawn")
                    value["paid"][page.slots] = chosen
                    value["visible"][page.markers] = visible
                elif (
                    f[reader + "_paid"].size or f[reader + "_visible"].size or receipt["specialty"]
                ):
                    raise ArithmeticError("Unexpected specialist")
            for name in JOBS:
                value = carry[name]
                value["p"][where] = f[name + "_p"]
                value["t"][where] = f[name + "_t"]
                if not np.isfinite(value["p"][where]).all():
                    raise ArithmeticError("Missing service result")
    return setup, work, carry


def summary(setup, work):
    totals = {}
    for pair, rows in work.items():
        item = {key: sum(u[key] for u in rows) for key in (*TOTAL, "base")}
        if len({u["threshold"] for u in rows}) != 1 or len({u["cold"] for u in rows}) != 1:
            raise ValueError("Conflicting initial states")
        if not np.isclose(item["base"] + item["view"] + item["emit"], item["seconds"]):
            raise ArithmeticError("Incorrect invoice")
        totals[pair] = dict(
            reader=pair[0],
            rule=pair[1],
            setup=rows[0]["cold"],
            cold_s=rows[0]["cold"] + item["seconds"],
            imports=setup["imports"],
            artifacts=setup["artifacts"],
            peak=max(u["peak"] for u in rows),
            threshold=rows[0]["threshold"],
            **item,
        )
    return totals


def ratios(work, totals):
    n = len(work[PAIRS[0]])
    g = np.random.default_rng(8273).multinomial(n, [1 / n] * n, 5000)
    warm = {pair: g @ np.array([u["seconds"] for u in rows]) for pair, rows in work.items()}
    for a in (
        (MAIN, "elastic"),
        (MAIN, "reserve"),
        ("complete_16", "elastic"),
        ("none", "elastic"),
        ("constant_16", "elastic"),
        ("mixed10_32", "elastic"),
        ("mixed10_8", "elastic"),
    ):
        for alt in PAIRS:
            if a == alt or (a != (MAIN, "elastic") and a[1] != alt[1] and a[0] != alt[0]):
                continue
            for key, metric in (("warm", "seconds"), ("cold", "cold_s")):
                numerator = warm[alt] + (totals[alt]["setup"] if key == "cold" else 0)
                den = warm[a] + (totals[a]["setup"] if key == "cold" else 0)
                low, high = np.quantile(numerator / den, [0.025, 0.975])
                yield dict(
                    reader=a[0],
                    rule=a[1],
                    other=alt[0],
                    display=alt[1],
                    clock=key,
                    speed=totals[alt][metric] / totals[a][metric],
                    low=low,
                    high=high,
                )


def verify(b, answers, carry, totals, prior):
    orders = read_orders()
    for name, p, t, tau in inputs(b, answers, JOBS):
        out = carry[name]
        ref = orders["none" if name in PACKED else name]
        if totals[name, "fixed"]["threshold"] != tau:
            raise ArithmeticError("Unexpected cutoff")
        sources = [("released" if name in PACKED else "masked", p, t)]
        if name in PACKED:
            x, y, _ = prior[name]
            sources.append(("ordered", np.clip(x, 0, 1), y))
        for kind, x, y in sources:
            ref_views = display(b, x, VIEW)[0]
            accepted = x >= tau
            actual = out["p"] >= tau
            for rule in VIEW:
                diff = ref_views[rule] != out["screens"][rule]
                yield dict(
                    reader=name,
                    rule=rule,
                    reference=kind,
                    paid=out["paid"].sum(),
                    released=out["visible"].sum(),
                    order_flips=(ref.paid != out["paid"]).sum(),
                    marker_flips=(ref.shown != out["visible"]).sum(),
                    max_error=np.abs(x - out["p"]).max(),
                    accepted=(accepted != actual).sum(),
                    sign=((t if kind == "released" else y) != out["t"]).sum(),
                    signed=((y != out["t"]) & accepted & actual).sum(),
                    spans=diff.sum(),
                    views=np.maximum.reduceat(diff, b.ptr[:-1], axis=1).sum(),
                )


def decisions_for_display(b, ans, p, sign, tau, screen, fixed):
    """Keep the original denominators, including eligibility at the fixed per-answer cap.

    The shared displays can cover answers too long for the fixed cap. Count those in
    overall coverage and separately in the detailed table, never in the restricted rate.
    The caller checks shared payment, containment and local limits with computed().
    """
    x, y, _ = decisions(b, ans, p, sign, tau, fixed)
    a, d, _, _, _ = facts(b, ans, screen, sign)
    # Columns 0,1 measure evidence decisions. Only 2..9 describe the display.
    src = [0, 1, 2, 3, 5, 4, 6, 11]
    np.testing.assert_array_equal(d[:, src], y[:, 2:])
    if np.array_equal(screen, fixed):
        np.testing.assert_array_equal(x[:, 2:], a[:, src])
    x[:, 2:] = a[:, src]
    if np.any(x[:, :-1] > y[:, :-1]):
        raise ArithmeticError("Rate above one")
    return x, y


def quality(b, ans, carry, totals):
    split = parts(b)
    draw = draws(b, seed=8273)
    tables = []
    effects = []
    levels = []
    stored_scores = {}
    metrics = ("f1", "signed", "zoom", "c48", "c112", "c224", "many", "short", "possible", "words")
    for reader in JOBS:
        out = carry[reader]
        q = out["screens"]
        _, _, _, rows = computed(b, ans, out["p"], out["t"], VIEW, q, split, draw, reader)
        levels += rows
        for rule in VIEW:
            tau = totals[reader, rule]["threshold"]
            x, y = decisions_for_display(b, ans, out["p"], out["t"], tau, q[rule], q["fixed"])
            for group, v in split.items():
                res = aggregate(x, y, np.vstack([v, draw * v]))
                stored_scores[reader, rule, group] = res
                tables.append(
                    dict(
                        reader=reader,
                        rule=rule,
                        split=group,
                        docs=v.sum(),
                        **dict(zip(metrics, res[0], strict=True)),
                    )
                )
    for group in ("clean", "official"):
        a = stored_scores[MAIN, "elastic", group]
        for pair in PAIRS:
            if pair == (MAIN, "elastic"):
                continue
            u = stored_scores[*pair, group]
            diff = a - u
            low, high = np.nanquantile(diff[1:], [0.025, 0.975], axis=0)
            for i, k in enumerate(metrics):
                effects.append(
                    dict(
                        reader=MAIN,
                        rule="elastic",
                        control=pair[0],
                        display=pair[1],
                        split=group,
                        metric=k,
                        estimate=a[0, i],
                        base=u[0, i],
                        change=diff[0, i],
                        low=low[i],
                        high=high[i],
                    )
                )
    return tables, effects, levels


def run(stage):
    b = read("test" if stage == "test" else "dev")
    data = stored(cache(b.name))
    group = order(b.text)
    if stage == "pilot":
        from src.marker_plan import Panel

        g = [Panel.load(b, data, group[0][:1])]
    else:
        g = panels(b, data, group)
    setup, invoices, carry = read_batch(stage, b, g, data)
    totals = summary(setup, invoices)
    speeds = list(ratios(invoices, totals))
    print("verified", stage, len(invoices), sum(len(v) for v in invoices.values()), flush=True)
    if stage == "pilot":
        return
    write("elastic_live_time", list(totals.values()))
    write("elastic_live_groups", [u for rows in invoices.values() for u in rows])
    write("elastic_live_ratios", speeds)
    ans = b.marks(release=True)
    report = list(verify(b, ans, carry, totals, prior_runs(b)[1]))
    write("elastic_live_parity", report)
    for r in report:
        if r["rule"] == "elastic":
            print(
                r["reader"], r["reference"], r["order_flips"], r["accepted"], r["views"], flush=True
            )
    score, effects, detail = quality(b, ans, carry, totals)
    write("elastic_live_scores", score)
    write("elastic_live_diff", effects)
    write("elastic_live_levels", detail)


if __name__ == "__main__":
    run(sys.argv[1])

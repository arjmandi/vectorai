"""Replay each locked inspector, retaining every measurement until after selection."""

import sys
import time

import numpy as np

from experiments.clause_inference import write
from experiments.opinion_select import READERS, check, inputs, model
from src.clause_data import CACHE, read
from src.opinion_buy import DIVISORS, PRIMARY, buy, features, order, permutations, predict
from src.opinion_law import blend, choose, show
from src.opinion_scores import (
    columns,
    comparison,
    draws,
    evidence,
    expectation,
    objective,
    pairs,
    point,
    selected,
)


def views(book, masks):
    return [np.repeat(m, np.diff(book.ptr), axis=0)[None, :, :] for m in masks]


def variants(book, a, b, s, first, paid, lock):
    yield "shared", a
    yield "lexical", b
    yield "external", s
    yield "first", first
    yield "paid", paid
    yield "fixed_paid", blend(book, first, s, 0.5)
    for mode in ("local", "independent"):
        start = blend(book, a, b, **lock["first"], mode=mode)
        yield "first_" + mode, start
        yield "paid_" + mode, blend(book, start, s, **lock["paid"], mode=mode)
        yield "paid_second_" + mode, blend(book, first, s, **lock["paid"], mode=mode)
    for code in ("left", "right", "cut_50_50"):
        yield (
            "first_" + code,
            {**first, "guess": blend(book, a, b, lock["first"]["alpha"], code)["guess"]},
        )
        yield (
            "paid_" + code,
            {**paid, "guess": blend(book, first, s, lock["paid"]["alpha"], code)["guess"]},
        )


def measure(book, answers, x, mask):
    c = columns(book, answers, mask)
    y, use = pairs(answers.tag, x["guess"], c)
    d = point(y, use)
    aux = {**selected(answers.tag, x["guess"], c), **evidence(book, answers, x)}
    d.update(
        {k: v for k, v in aux.items() if k not in ("inspect", "signed", "acc")},
        objective=objective(aux),
    )
    return y, d


def assignments(book, first, mask, a, b, costs, lock):
    groups = order(book.text)
    charges, x = features(book, first, mask, a, b, costs)
    charges.update(predict(x, lock["regression"]))
    plans = {name: buy(groups, costs, pay) for name, pay in charges.items()}
    return groups, plans, charges


def sample(plan, groups, costs):
    # Uniform mixture is a retrospective average at exactly the realized primary spend.
    # It can violate individual caps on each realization.
    u = np.zeros_like(plan, dtype=float)
    for ids in groups:
        mass = (plan[:, ids] * costs[ids]).sum((1, 2))
        u[:, ids, :] = mass[:, None, None] / costs[ids].sum()
    return u


def odds_table(gain, first, paid, prior, after, pay, costs, z):
    for kind in ("all", "silence", "mentioned", "right", "wrong"):
        keys = dict(
            all=np.ones_like(gain, bool),
            silence=first["guess"] == 0,
            mentioned=first["guess"] > 0,
            right=prior["accuracy"] > 0,
            wrong=prior["accuracy"] == 0,
        )
        for group, mask in [
            ("all", keys[kind]),
            ("bought", keys[kind] & z),
            ("left", keys[kind] & ~z),
        ]:
            if not np.any(mask):
                continue
            yield dict(
                prediction=kind,
                group=group,
                n=mask.sum(),
                windows=costs[mask].sum(),
                forecast=pay[mask].mean(),
                gain=gain[mask].mean(),
                strict_gain=(gain[mask] > 0).mean(),
                strict_loss=(gain[mask] < 0).mean(),
                verdict=(first["guess"][mask] != paid["guess"][mask]).mean(),
                acc_gain=(after["accuracy"][mask] - prior["accuracy"][mask]).mean(),
                initial=prior["inspection"][mask].mean(),
                last=after["inspection"][mask].mean(),
            )


def run(stage):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    lock = check()
    book = read(stage)
    n = len(book.keys) * len(book)
    a, b = [model(name, stage) for name in READERS[:2]]
    work, costs = inputs(book)
    t0 = time.perf_counter()
    first = blend(book, a, b, **lock["first"])
    z = show(book, first)
    groups, plans, prices = assignments(book, first, z, a, b, costs, lock)
    gidx = np.empty(len(book), int)
    for i, ids in enumerate(groups):
        gidx[ids] = i
    save = dict(
        length=np.array([len(w.ids) for w in work], np.int16),
        doc=np.array([w.doc for w in work]),
        statement=np.array([w.topic for w in work]),
        group=gidx,
        costs=costs,
        divisors=DIVISORS,
        **plans,
    )
    np.savez_compressed(CACHE / f"opinion-paid-{stage}.npz", **save)
    print(
        "prepared", stage, n, len(work), len(groups), round(time.perf_counter() - t0, 3), flush=True
    )
    s = model("external", stage)
    paid = blend(book, first, s, **lock["paid"])
    w = show(book, paid)
    answers = book.marks(release=stage == "test")
    prior, use = pairs(answers.tag, first["guess"], columns(book, answers, z))
    after, _ = pairs(answers.tag, paid["guess"], columns(book, answers, w))
    gain = after["inspection"] - prior["inspection"]
    plans["random"] = permutations(groups, costs)
    plans["uniform"] = sample(plans[PRIMARY], groups, costs)
    plans["ceiling"] = buy(groups, costs, gain)
    primary = DIVISORS.index(8)
    base = {}
    controls = []
    for name, x in variants(book, a, b, s, first, paid, lock):
        m = show(book, x)
        y, info = measure(book, answers, x, m)
        base[name] = y
        ref = first if name.startswith("first") else paid
        view = z if name.startswith("first") else w
        controls.append(
            dict(
                method=name,
                **info,
                moves=(x["guess"] != ref["guess"]).sum(),
                decisions=((m != view).sum(1) > 0).sum(),
                changes=(m != view).sum(),
            )
        )
    main = []
    bills = []
    pairs_list = []
    diffs = []
    reps = draws(groups)
    ref = lock["direct"]
    by_price = []
    for k, j in enumerate(DIVISORS):
        pool = {k: base[k] for k in ("shared", "external", "lexical", "first", "paid")}
        for name, plan in plans.items():
            active = plan[k]
            expense = active * costs
            for i, gr in enumerate(groups):
                cap = costs[gr].sum() // j
                observed = expense[gr].sum()
                if observed > cap + 1.0e-9:
                    raise ArithmeticError("Overspent")
                bills.append(
                    dict(
                        divisor=j,
                        method=name,
                        group=i,
                        documents=len(gr),
                        windows=costs[gr].sum(),
                        limit=cap,
                        bought=active[gr].sum(),
                        spend=observed,
                        unspent=cap - observed,
                    )
                )
            y = expectation(prior, after, active)
            pool[name] = y
            score = point(y, use)
            main.append(
                dict(
                    divisor=j,
                    method=name,
                    reviewed=active.sum(),
                    windows=expense.sum(),
                    padded=expense.sum() * 512,
                    fraction=expense.sum() / costs.sum(),
                    correctable=(np.maximum(gain, 0.0) * active).sum() / n,
                    damage=(-np.minimum(gain, 0.0) * active).sum() / n,
                    reward=(gain * active).sum() / n,
                    **score,
                )
            )
            if active.dtype == bool and (j == 8 or name in (PRIMARY, ref, "ceiling")):
                x = choose(book, first, paid, active)
                mixed = np.where(views(book, [active])[0], w, z)
                actual, info = measure(book, answers, x, mixed)
                assert all(np.allclose(actual[key], y[key], atol=1.0e-15, rtol=0.0) for key in y)
                controls.append(
                    dict(
                        method=f"{name}_{j}",
                        **info,
                        moves=(x["guess"] != first["guess"]).sum(),
                        decisions=((mixed != z).sum(1) > 0).sum(),
                        changes=(mixed != z).sum(),
                    )
                )
        if j == 8:
            print(
                "inspection",
                [
                    (name, round(value["inspection"].mean(), 6))
                    for name, value in pool.items()
                    if name in (PRIMARY, ref, "first", "paid", "external", "random", "ceiling")
                ],
                flush=True,
            )
        for name, y in pool.items():
            if name == PRIMARY or (
                j != 8 and name not in ("first", "paid", "random", ref, "external", "ceiling")
            ):
                continue
            level = 0.975 if j == 8 and name in (ref, "random") else 0.95
            for line in comparison(groups, reps, pool[PRIMARY], y, use, level):
                diffs.append(dict(divisor=j, method=PRIMARY, against=name, **line))
        for gr, ids in enumerate(groups):
            by_price.append(
                dict(
                    divisor=j,
                    group=gr,
                    pairs=len(ids) * len(book.keys),
                    max_windows=costs[ids].sum() // j,
                    **{name: value["inspection"][ids].mean() for name, value in pool.items()},
                )
            )
    chosen = plans[PRIMARY][primary]
    for i, _doc in enumerate(book.identifiers):
        for topic, _statement in enumerate(book.keys):
            ij = (i, topic)
            pairs_list.append(
                dict(
                    doc=i,
                    statement=topic,
                    group=gidx[i],
                    windows=costs[ij],
                    offer=prices[PRIMARY][ij],
                    bought=int(chosen[ij]),
                    direct=int(plans[ref][primary][ij]),
                    prior=prior["inspection"][ij],
                    paid=after["inspection"][ij],
                    gain=gain[ij],
                )
            )
    rows = list(odds_table(gain, first, paid, prior, after, prices[PRIMARY], costs, chosen))
    for label, items in [
        ("responses", controls),
        ("invoices", bills),
        ("scores", main),
        ("diff", diffs),
        ("diagnosis", rows),
        ("pairs", pairs_list),
        ("groups", by_price),
    ]:
        write("opinion_" + label + "_" + stage, items)
    print("done", stage, round(time.perf_counter() - t0, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

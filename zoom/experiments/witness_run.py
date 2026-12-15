"""Causal replays using only the purchased numerical responses."""

import numpy as np

from src.audit_policy import initial, proposed
from src.audit_run import feedback, pairs, rows, sample
from src.finite_audit import prefix
from src.rank_forecast import opening

from .witness_data import DEV
from .witness_fit import DYNAMIC, GOALS, model
from .witness_orders import nominal, signals


def run(task, a, buy, name, goal, rule, seed, mode="rows", fast=None):
    k, arc = GOALS[goal]
    split = task if task in DEV else "all"
    rng = np.random.default_rng(seed)
    same = name.startswith("equal_")
    key = name.removeprefix("equal_")
    if key.startswith("feedback_"):
        assert mode == "rows"
        w = key.removeprefix("feedback_")
        setup = {"model": model(w, split)} if w in DYNAMIC else {"gamma": float(w)}
        return feedback(a, buy, rule, rng, k, arc, **setup, same=same)
    first = opening(a)[:, 0]
    if name == "equal_source":
        first = np.zeros_like(first)

    def ranking(a, first_response):
        kind = key.removesuffix("_per_word")
        if name == "equal_source":
            return proposed(np.broadcast_to(-np.arange(8), a["prior"].shape), first)
        if fast is None:
            v = signals(a, first_response, goal, split)[kind]
        else:
            v = fast(a, first_response, kind)
        if key != kind:
            if kind == "cheap":
                v = np.exp(np.clip(initial(a), -70, 70))
            v = v / nominal(a)
        return proposed(v, first)

    if mode == "rows":
        return rows(a, buy, rule, rng, k, arc, first, ranking, same)
    return pairs(a, buy, rule, rng, k, arc, first, ranking, mode, same)


def verify(c, order, goal, step, req, grades, rule, seed, mode="rows"):
    tally = np.zeros(c.shape, "i")

    def buy(i, j):
        np.add.at(tally, (i, j), 1)
        return c.raw[i, j, :5]

    y = run(c.task, c.a, buy, order.name, goal, rule, seed, mode)
    a = sample(rule, np.random.default_rng(seed))
    if mode == "rows":
        cut = prefix(req.question[a], rule.allowed)
        mask = (step <= cut) | a[:, None]
        audited = np.broadcast_to(a[:, None], step.shape)
    else:
        audited = np.zeros_like(step, bool)
        audited[step > 0] = a
        time = req.conservative if mode == "opening" else req.exact
        cut = prefix(time[audited], rule.allowed)
        mask = (step <= cut) | audited
    np.testing.assert_array_equal(y.mask, mask)
    np.testing.assert_array_equal(tally, mask)
    i = np.arange(len(mask))
    selected = np.where(mask, c.score, -np.inf).argmax(1)
    np.testing.assert_array_equal(y.choice, selected)
    mistakes = (req.target & ~mask).any(1)
    if not rule.allowed:
        np.testing.assert_array_equal(mistakes, req.question > cut)
    val = grades[i, y.choice]
    same_choice = y.choice == np.argmax(c.score, axis=1)
    assert np.all(same_choice | mistakes)
    if goal == "point":
        np.testing.assert_array_equal(~same_choice, mistakes)
    return dict(
        seed=seed,
        mode=mode,
        limit=rule.misses,
        sample=rule.audit,
        cut=cut,
        rounds=len(y.waves),
        waves="|".join(map(str, y.waves)),
        count=int(mask.sum()),
        audit=int(audited.sum()),
        extra=int((audited & (step > cut)).sum()),
        tokens=int(c.cost[mask].sum()),
        miss=int(mistakes.sum()),
        changed=int((~same_choice).sum()),
        em=val[:, 0].mean(),
        f1=val[:, 1].mean(),
        source=val[:, 2].mean(),
        supported=val[:, 3].mean(),
    )

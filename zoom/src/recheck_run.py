"""Authorize the entire wave before calling a reader. Input callbacks get only paid sites."""

from dataclasses import dataclass

import numpy as np

from .recheck import Screen, opening_cost, orders, resolution, scores
from .recovery import Context, norm, predict


@dataclass
class Sale:
    pick: np.ndarray
    quote: np.ndarray
    full_read: np.ndarray
    visited: np.ndarray
    rival: np.ndarray
    initial: np.ndarray
    late: np.ndarray
    layers: np.ndarray
    rounds: int
    switch: np.ndarray
    priority: np.ndarray
    forecast: np.ndarray


def divide(n, size=128):
    if n < 1 or size < 1:
        raise ValueError("Check number of requests")
    return [np.arange(k, min(k + size, n)) for k in range(0, n, size)]


def allowance(c, opening, plan, blocks):
    balance = []
    for group in blocks:
        new = 12 * plan.cap * len(group) - plan.probe.depth * int(opening[group].sum())
        if new < 0:
            raise ArithmeticError("Opening exceeds budget")
        balance.append(new // 12)
    if not np.array_equal(np.concatenate(blocks), c.r):
        raise ValueError("Blocks must cover each question in order")
    return balance


def bid(x, task, tree):
    c = x.c
    return np.asarray(predict(tree, x.inputs(task == "blind")), float).reshape(c.n, 8)


def before(x, odds, plan, blocks, balance):
    c = x.c
    price = 1 + plan.premium * c.stress
    value = odds * price
    ordered = np.zeros_like(value, bool)
    if plan.route == "last":
        value[c.r, c.first] = 0
    for g, available in zip(blocks, balance, strict=True):
        spending = available * plan.share // 100
        ordered[g] = orders(
            value[g], c.full[g], spending, c.first[g] if plan.route == "paired" else None
        )
    return ordered


def strongest(c, seen, paid):
    """Only entries in seen are populated. Never score masked quotations."""
    v = np.full((c.n, 8), -np.inf, dtype=float)
    v[seen] = scores(c.a["prior"][seen], paid[seen])
    v[c.r, c.first] = -np.inf
    return np.where(np.isfinite(v).any(1), v.argmax(1), -1)


def resolve(x, odds, plan, blocks, balance, seen, paid, rival, compare):
    c = x.c
    r, a = c.r, c.first
    switch = np.zeros(c.n, bool)
    later = np.zeros_like(seen, bool)
    law = np.full((c.n, 4), np.nan)
    weight = 1 + plan.premium * c.stress
    value = odds[r, a] * weight[r, a]
    i = np.flatnonzero((rival >= 0) & ~seen[r, a])
    if len(i):
        j = rival[i]
        if plan.route == "paired" or not seen[i, j].all():
            raise ArithmeticError("Unauthorized comparison")
        if plan.route == "score":
            p = c.a["prior"]
            q = p[i, j] + 1.5 * norm(paid[i, j])
            t = p[i, a[i]] + 1.5 * norm(x.short[i])
            switch[i] = (q > t) | ((q == t) & (j < a[i]))
        else:
            law[i] = compare(x.challenge(i, j, paid[i, j]))
            switch[i], value[i] = resolution(law[i], weight[i, a[i]], weight[i, j])
    if plan.route == "last":
        if np.any(seen[r, a]):
            raise ArithmeticError("Leader already read")
        v = np.zeros_like(odds)
        v[r, a] = value
        for g, total in zip(blocks, balance, strict=True):
            left = total - int(c.full[g][seen[g]].sum())
            later[g] = orders(v[g], c.full[g], left)
    return switch, later, value, law


def serve(a, plan, read_short, read_full, offer, compare=None, block=128, tick=None, context=None):
    """offer and compare receive only revealed forecasts. read_full gets absolute (row, rank)."""

    def stamp(phase):
        if tick is not None:
            tick(phase)

    c = Context(a) if context is None else context
    if c.a is not a:
        raise ValueError("Inconsistent inputs")
    blocks = divide(c.n, block)
    r, top = c.r, c.first
    initial = opening_cost(c, plan.probe)
    bank = allowance(c, initial, plan, blocks)
    cost = initial * plan.probe.depth
    paid = np.full((c.n, 8, 5), np.nan, "d")
    seen = np.zeros_like(c.full, bool)
    rounds = 1

    def buy(mask):
        nonlocal rounds
        if not mask.any():
            return
        if rounds >= 3 or (seen & mask).any():
            raise ArithmeticError("Duplicate or unexpected wave")
        for group, total in zip(blocks, bank, strict=True):
            if c.full[group][(mask | seen)[group]].sum() > total:
                raise ArithmeticError("Attempt to overspend")
        i, j = np.nonzero(mask)
        stamp("decision")
        ans, debit = read_full(i, j)
        if (
            not np.array_equal(debit, c.full[i, j])
            or ans.shape != (len(i), 5)
            or not np.isfinite(ans).all()
            or (ans[:, 0] < 0).any()
            or (ans[:, 0] >= ans[:, 1]).any()
            or not np.equal(ans[:, :2], np.floor(ans[:, :2])).all()
        ):
            raise ValueError("Invalid complete observation")
        paid[i, j] = ans
        seen[i, j] = True
        rounds += 1

    stamp("decision")
    y, debit = read_short(r, top, plan.probe)
    if not np.array_equal(debit, initial):
        raise ValueError("Opening price changed")
    x = Screen(c, plan.probe, y)
    odds = np.asarray(offer(x, plan.task), float)
    if (
        odds.shape != c.full.shape
        or odds.min() < 0
        or odds.max() > 1
        or not np.isfinite(odds).all()
    ):
        raise ValueError("Check opening prices")
    stamp("prediction")
    now = before(x, odds, plan, blocks, bank)
    buy(now)
    rival = strongest(c, seen, paid)
    switch, later, value, law = resolve(x, odds, plan, blocks, bank, seen, paid, rival, compare)
    stamp("prediction")
    buy(later)
    first_paid = seen[r, top]
    pick = np.where(switch, rival, top)
    # Re-establish the complete score order, including retrieval tie priority.
    complete = np.full((c.n, 8), -np.inf)
    complete[seen] = scores(c.a["prior"][seen], paid[seen])
    pick[first_paid] = complete[first_paid].argmax(1)
    if (pick < 0).any() or (~seen[r, pick] & (pick != top)).any():
        raise ArithmeticError("Returned an unread passage")
    bought = seen[r, pick]
    quote = y[:, :2].copy()
    quote[bought] = paid[r[bought], pick[bought], :2]
    cost = cost + 12 * np.sum(c.full * seen, axis=1)
    if any(cost[g].sum() > 12 * plan.cap * len(g) for g in blocks):
        raise ArithmeticError("Budget invariant failed")
    stamp("decision")
    return Sale(
        pick,
        quote.astype(int),
        bought,
        seen,
        rival,
        initial,
        later[r, top],
        cost,
        rounds,
        switch,
        value,
        law,
    )

"""Reference-only evaluation and policy registry. Never imported by the purchasing code."""

from dataclasses import asdict
from itertools import product

import numpy as np

from .recheck import ROUTES, TASKS, Plan, Probe, classes

CAPS = (128, 160, 192, 256, 320)
PRIMARY = Probe("decay", 48, 12)
METRICS = ("f1", "hit", "late", "hard")


def registry(probe):
    for cap in CAPS:
        expanded = probe.width == 48 and cap in (128, 192, 256)
        for task, premium, route in product(
            TASKS if expanded else ("need",), (0, 3, 15) if expanded else (3,), ROUTES
        ):
            for share in ((50, 65, 80) if expanded else (65,)) if route == "last" else (100,):
                yield Plan(probe, task, route, cap, premium, share)


def primary():
    for cap in (128, 256):
        a = Plan(PRIMARY, "need", "last", cap, 3, 65)
        for route in ("paired", "free", "score"):
            yield a, Plan(PRIMARY, "need", route, cap, 3, 100)
        for task in ("blind", "path"):
            yield a, Plan(PRIMARY, task, "last", cap, 3, 65)


def properties(plan):
    return dict(
        name=plan.name,
        **asdict(plan.probe),
        task=plan.task,
        route=plan.route,
        cap=plan.cap,
        premium=plan.premium,
        share=plan.share,
    )


def champion(rows):
    if not rows:
        raise ValueError("Empty policy set")
    return min(rows, key=lambda x: (x["excess"], x["cap"], -x["f1"], -x["hit"], x["name"]))


def evaluate(reply, hit, late, hard):
    if not late.any() or not hard.any() or reply.shape != (len(hit), 2):
        raise ValueError("Invalid reference groups")
    y = reply[:, 1]
    return dict(
        em=reply[:, 0].mean(), f1=y.mean(), hit=hit.mean(), late=y[late].mean(), hard=y[hard].mean()
    )


def outcome(first, full_quote, short_quote, winner, sale):
    """Check equivalence for all four purchase routes. See §§558–560."""
    n = len(winner)
    r = np.arange(n)
    same = np.all(short_quote == full_quote[r, first], axis=1)
    original = same & (winner == first)
    cover = original | sale.visited[r, winner]
    complete = sale.visited[r, first]
    state = classes(first, same, winner, sale.rival)
    correct = (sale.pick == winner) & np.all(sale.quote == full_quote[r, winner], axis=1)
    lost = ~complete & sale.switch & (state == 0)
    stayed = ~complete & ~sale.switch & (state == 2)
    if not np.array_equal(cover.astype(int), correct.astype(int) + lost + stayed):
        raise ArithmeticError("Inconsistent observed losses")
    if not np.array_equal((state == 2), sale.visited[r, winner] & (winner != first)):
        raise ArithmeticError("Rival not maximal")
    return (
        dict(
            first=int(original.sum()),
            available=int(cover.sum()),
            matches=int(correct.sum()),
            override=int(lost.sum()),
            refused=int(stayed.sum()),
            wrong_first=int((state == 1).sum()),
            unseen=int((state == 3).sum()),
            bought_wrong=int(((state == 1) & complete).sum()),
        ),
        state,
        correct,
    )


def diagnosis(sale, state):
    mask = np.isfinite(sale.forecast).all(1)
    if mask.any() and np.any(sale.rival[mask] < 0):
        raise ArithmeticError("Conditioned on unavailable rival")
    x = sale.forecast[mask]
    z = state[mask]
    observed = np.eye(4)[z]
    error = ((x - observed) ** 2).sum()
    return dict(
        decisions=len(z),
        flipped=int(sale.switch[mask].sum()),
        last_at_rival=int(sale.late[mask].sum()),
        brier_total=error,
        **{f"expected_{s}": float(x[:, k].sum()) for k, s in enumerate(("w", "d", "r", "u"))},
        **{f"realized_{s}": int((z == k).sum()) for k, s in enumerate(("w", "d", "r", "u"))},
    )

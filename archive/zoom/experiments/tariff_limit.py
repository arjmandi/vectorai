"""Independent set certificate. No native scheduler, stored decisions or frontier arithmetic."""

import itertools
from fractions import Fraction

import numpy as np

from src.vertex_study import verify

from .carry_plan import THRESHOLD, source
from .common import write
from .rooted_data import tab

END = (8, 16, 32)
MAX = (9, 18, 36)
DUE = (4, 2, 1, 0)
FINISH = (2, 1, 1)
DATES = tuple(itertools.product(range(4), repeat=3))


def certificate(branches, words, bill, mass, actual):
    """Use Python sets of addresses. Condition only the witness, never the cheap rule."""
    menus = [[frozenset(map(int, r[:d])) for r in branches] for d in END]
    items = tuple(map(int, words))
    cost = tuple(map(int, bill))
    states = tuple(range(8))

    def amount(ids):
        return sum(items[i] for i in ids)

    def union(t, possible):
        return set().union(*(menus[t][v] for v in possible))

    required = sum(FINISH[t] * amount(menus[t][actual]) for t in range(3))
    # A hindsight lower bound from every nonanticipating path on this response.
    dates = []
    for when in DATES:
        c = sum(DUE[when[j]] * cost[j] for j in range(3))
        w = 0
        visible = set()
        possible = states
        for t in range(3):
            for j, d in enumerate(when):
                if d == t:
                    possible = tuple(m for m in possible if (m ^ actual) & (1 << j) == 0)
            visible.update(union(t, possible))
            if len(visible) > MAX[t]:
                break
            w += FINISH[t] * amount(visible)
        else:
            dates.append((c, w))
    if not dates or min(v for _, v in dates) != required:
        raise ArithmeticError("The exact full display must be feasible")
    # The simple deployable controller. Actual[m] is consulted only *after* deciding to pay.
    available = set(range(3))
    possible = states
    shown = set()
    paid = 0
    context = 0
    for t in range(3):
        while True:
            new = shown.union(union(t, possible))
            if len(new) <= MAX[t]:
                shown = new
                context += FINISH[t] * amount(shown)
                break
            choices = []
            for j in sorted(available):
                score = 0.0
                for side in range(2):
                    group = tuple(m for m in possible if (m >> j) & 1 == side)
                    p = sum(float(mass[m]) for m in group)
                    gain = len(new) - len(shown.union(union(t, group)))
                    score += p * gain
                choices.append((-score / cost[j], cost[j], j))
            _, _, j = min(choices)
            paid += DUE[t] * cost[j]
            available.remove(j)
            possible = tuple(m for m in possible if (m ^ actual) & (1 << j) == 0)
        if not menus[t][actual].issubset(shown):
            raise ArithmeticError("Unsafe controller")
    if (paid, context) not in dates:
        raise ArithmeticError("Controller missed by independent date enumeration")
    return dict(
        feasible=len(dates),
        minimum=min(c for c, _ in dates),
        required=required,
        one=min(c + w for c, w in dates),
        simple=paid,
        words=context,
    )


def main():
    for k in ("TARIFF-RESULTS", "TARIFF-CHECK", "CARRY-THRESHOLD"):
        verify(k + ".sha256")
    rows = []
    for x, orders, cost, fn in source("test"):
        with np.load(fn, allow_pickle=False) as t:
            response = t["z"][:, :3].astype(float)
        panel = []
        for i, v in enumerate(response):
            actual = sum((1 << j) for j in range(3) if v[j] >= THRESHOLD)
            panel.append(
                certificate(orders["given"][i], x.cost[i], cost[i], orders["mass"][i], actual)
            )
        rows.append(
            dict(
                book=x.book,
                n=len(panel),
                attempted=64 * len(panel),
                **{k: sum(v[k] for v in panel) for k in panel[0]},
            )
        )
        print("checked", x.book, len(panel), flush=True)
    total = {k: sum(v[k] for v in rows) for k in rows[0] if k != "book"}
    previous = {(v["method"], float(v["quote"])): v for v in tab("tariff_costs")}
    for key, method, attr, rate in [
        ("minimum", "lower", "review", 0),
        ("required", "all", "required", 0),
        ("one", "lower", "total", 1),
        ("simple", "reduction", "review", 0),
    ]:
        if total[key] != 4 * Fraction(previous[method, rate][attr]):
            raise ArithmeticError("Mismatch in " + key)
    if total["words"] != total["required"] + 4 * Fraction(previous["reduction", 0]["extra"]):
        raise ArithmeticError("Independent context count disagrees")
    zero = Fraction(total["simple"], total["minimum"])
    infinity = Fraction(total["words"], total["required"])
    factor = max(zero, infinity)
    write("tariff_independent", rows)
    write(
        "tariff_limit",
        [
            dict(
                **total,
                zero=float(zero),
                infinity=float(infinity),
                numerator=factor.numerator,
                denominator=factor.denominator,
                ceiling=float(factor),
            )
        ],
    )
    print("verified", factor, float(factor), flush=True)


if __name__ == "__main__":
    main()

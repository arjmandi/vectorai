"""Exact lower limits from feasible branch histories, plus a joint price sweep."""

from collections import defaultdict
from fractions import Fraction
from itertools import product

import numpy as np

from .carry import COMPAT, POWERS, incidence
from .tariff import CAP, EXIT, GRID, REACH, steps

DATES = np.array(list(product(range(4), repeat=3)))
MASKS = np.sum((DATES[:, None, :] <= np.arange(3)[None, :, None]) * (1 << np.arange(3)), axis=2)
WEIGHT = np.r_[REACH, 0][DATES]
STATIC = ("all", "unpriced", "fixed_unpriced", "reduction", "cheap", "uniform", "strict")
COMPARE = ("fixed", *STATIC)


def hull(items):
    result = []
    for a, b in sorted((int(x), int(y)) for x, y in items):
        if result and result[-1][1] <= b:
            continue
        while len(result) >= 2:
            x, y = result[-2]
            u, v = result[-1]
            if (u - x) * (v - b) < (a - u) * (y - v):
                break
            result.pop()
        result.append((a, b))
    if not result:
        raise ValueError("No line")
    return result


def hindsight(given, cost, words, state):
    """Retain safety along just one realized path. Dates may be chosen in hindsight."""
    n = len(state)
    if state.shape != (n,) or state.dtype.kind not in "ui" or np.any((state < 0) | (state >= 8)):
        raise ValueError("Missing assignment")
    charges = cost.astype(np.int64) @ WEIGHT.T
    valid = np.ones((n, len(DATES)), bool)
    view = np.zeros((*valid.shape, 512), bool)
    display = np.zeros_like(valid, dtype=np.int64)
    required = np.zeros(n, np.int64)
    for t, bank in enumerate(incidence(given)):
        possible = COMPAT[state[:, None], MASKS[None, :, t]]
        view |= (bank[:, None, :] & possible[:, :, None]) != 0
        valid &= view.sum(2) <= CAP[t]
        base = (bank & POWERS[state, None]) != 0
        if np.any(~view & base[:, None, :]):
            raise ArithmeticError("Dropped a required item in the lower bound")
        display += EXIT[t] * np.sum(
            np.broadcast_to(words[:, None, :], view.shape), axis=2, where=view, dtype=np.int64
        )
        required += EXIT[t] * np.sum(words, axis=1, where=base, dtype=np.int64)
    return [
        hull(zip(c[v], w[v], strict=True)) for c, w, v in zip(charges, display, valid, strict=True)
    ], required


def event(table, current, kind, knots, points):
    """Accumulate the spend of the active line at zero and the jumps at every switch."""
    if len(points) != len(knots) + 1:
        raise ValueError("Inconsistent line count")
    a, b = map(int, points[0])
    x, y = current[kind]
    current[kind] = (a + x, b + y)
    for quote, (u, v) in zip(knots, points[1:], strict=True):
        u, v = int(u), int(v)
        x, y = table[quote][kind]
        table[quote][kind] = (x + u - a, y + v - b)
        a, b = u, v


def empty():
    return defaultdict(lambda: defaultdict(lambda: (0, 0))), defaultdict(lambda: (0, 0))


def point(line, x):
    if x is None:
        return line[1]
    return line[0] * x.denominator + line[1] * x.numerator


def extrema(table, initial):
    """Find infima and suprema analytically. A discontinuity needs both one-sided bills."""
    state = dict(initial)
    if set(state) != {"adaptive", "lower", *COMPARE}:
        raise ValueError("Incomplete alternatives")
    record = {}

    def track(key, a, b, x, side):
        if b <= 0:
            raise ValueError("Nonpositive bill")
        for label in ("min", "max"):
            old = record.get((key, label))
            if old is None or (
                a * old["den"] > b * old["num"]
                if label == "max"
                else a * old["den"] < b * old["num"]
            ):
                record[key, label] = dict(
                    method=key,
                    extreme=label,
                    price=str(x) if x is not None else "infinity",
                    side=side,
                    num=a,
                    den=b,
                    ratio=a / b,
                )

    lo = Fraction(0)
    interior = 0
    for hi in [*sorted(table), None]:
        if hi is not None and hi <= lo:
            raise ValueError("Unordered switches")
        for x, side in ((lo, "at"), (hi, "left")):
            own = point(state["adaptive"], x)
            limit = point(state["lower"], x)
            if own < limit:
                raise ArithmeticError("Spent less than the best legal hindsight policy")
            track("further", own, limit, x, side)
            best = min(point(state[k], x) for k in COMPARE)
            track("cheapest", best, own, x, side)
            for k in COMPARE:
                track(k, point(state[k], x), own, x, side)
        # Competitor switches can occur strictly inside a policy interval.
        others = hull([state[k] for k in COMPARE])
        for x in steps(others):
            if x > lo and (hi is None or x < hi):
                interior += 1
                best = min(point(state[k], x) for k in COMPARE)
                track("cheapest", best, point(state["adaptive"], x), x, "inside")
        if hi is None:
            break
        for key, (a, b) in table[hi].items():
            u, v = state[key]
            state[key] = (a + u, b + v)
        lo = hi
    return [dict(**row, switches=len(table), internal=interior) for row in record.values()]


def price_panel(raw):
    """Integer lines in quarter units. The last coordinate is shared required words."""
    out = []
    base = raw["all"]
    if not np.all(base[:, :, 1] == 0):
        raise ArithmeticError("Full review cannot have extras")
    for j, k in enumerate(GRID):
        reference = base[:, j, 0] + (k / 32) * base[:, j, 2]
        by_kind = {}
        for kind, bills in raw.items():
            a, b, c = bills[:, j, :].astype(float).T
            if np.any(c != base[:, j, 2]) or np.any(b < 0):
                raise ArithmeticError("Missing reference")
            cost = a + (k / 32) * (b + c)
            by_kind[kind] = cost
            out.append(
                dict(
                    quote=k / 32,
                    method=kind,
                    n=len(a),
                    review=a.sum() / 4,
                    required=c.sum() / 4,
                    extra=b.sum() / 4,
                    avoidable=(a + (k / 32) * b).sum() / 4,
                    total=cost.sum() / 4,
                    ratio=reference.sum() / cost.sum(),
                    floor=c.sum() * (k / 32) / 4,
                )
            )
        for kind, a in by_kind.items():
            if np.any(a < by_kind["lower"]):
                raise ArithmeticError("Broken path lower bound for " + kind)
    return out

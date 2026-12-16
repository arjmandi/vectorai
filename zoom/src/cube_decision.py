"""Replay all exact decisions, paid public metrics and independent numerical audits."""

from fractions import Fraction as F
from time import perf_counter

import numpy as np

from . import cube_budget as numeric
from . import cube_exact as exact
from .cube_models import FIRST, LABELS, PROBES, SCORE
from .cube_solve import ORDER

CAPS = (40, 50, 60, 70, 80, 100)
MORE = (60, 80, 100)
PRIMARY = 60
ORACLE = "oracle"
STAGE = "initial"
STATIC = "fixed"
TRIGGER = ("answer", "before", "abstain", "amend_oracle")


def effective(table, chosen, start=None):
    """For each question report realized charges and quality of the last screen only."""
    a = np.asarray(chosen)
    if a.shape != (table.n,) or a.dtype.kind not in "iu" or a.min() < -1 or a.max() > 15:
        raise ValueError("Check screen choices")
    base = a if start is None else np.asarray(start)
    if start is not None and (
        base.shape != a.shape
        or base.dtype.kind not in "iu"
        or min(base) < 1
        or max(base) > 15
        or np.any(a <= 0)
        or not np.all((base & a) == base)
    ):
        raise ValueError("Amendments require a paid subset")
    kept = base == a
    paid = (a >= 0).astype(int)
    changed = (~kept).astype(int)
    rows = np.arange(table.n)

    def final(v):
        return v[rows, a] * paid

    def charge(v):
        return final(v) + v[rows, base] * changed

    last = paid * ORDER[a]
    return dict(
        first=base,
        final=a,
        calls=paid + changed,
        extra=changed,
        abstain=final(table.unknown) + 1 - paid,
        answered=paid - final(table.unknown),
        em=final(table.em),
        f1=final(table.f1),
        paragraphs=last,
        processed=last + changed * ORDER[base],
        tokens=charge(table.price),
        output=charge(table.output),
        seconds=charge(table.seconds),
        first_time=charge(table.first),
        prepare=charge(table.prepare),
    )


def fixed(screens, estimates):
    if not screens:
        raise ValueError("Need a book")
    n = len(screens)
    menu = {f"mask{s}": np.full(n, s) for s in range(16)}
    menu["abstain_all"] = np.full(n, -1)
    cheap = [screen.heuristic() for screen in screens]
    for k in cheap[0]:
        menu[k] = np.array([a[k] for a in cheap])
    for key in ("direct", "field"):
        v = estimates[key]
        for count in range(1, 5):
            out = []
            for i, x in enumerate(screens):
                group = np.flatnonzero(ORDER == count)
                s = min(group, key=lambda a, j=i, p=x.price, y=v: (-y[j, a], p[a], a))
                out.append(s)
            menu[key + str(count)] = np.array(out, int)
    if len(menu) != 53:
        raise ArithmeticError("Incorrect comparison menu")
    return menu


def threshold(table):
    return sum(table.grades[:, 15]) - F(table.n, 100)


def single(table, label, estimates, caps, minimum=None):
    fees = table.price
    start = perf_counter()
    boundary = exact.one(fees, estimates)
    time = perf_counter() - start
    for pct in caps:
        amount = int(fees[:, 15].sum()) * pct // 100
        tic = perf_counter()
        choice = boundary.choose(amount, minimum)
        select = perf_counter() - tic
        ref = numeric.first(fees, estimates, pct, None if minimum is None else float(minimum))
        pair = exact.verify(choice, ref, estimates)
        if minimum is None and (pair["exact_delta"] < 0 or pair["exact_delta"] > 1e-8):
            raise ArithmeticError("Budget discrepancy across exact and numerical paths")
        actual = effective(table, choice.index)
        if (
            actual["tokens"].sum() != choice.paid
            or choice.paid > choice.cap
            or not choice.index.min()
        ):
            raise ArithmeticError("Unpaid prompt")
        if minimum is not None and choice.utility < minimum:
            raise ArithmeticError("Oracle failed to reach threshold")
        yield (
            choice,
            actual,
            dict(
                label=label,
                pct=pct,
                nominal=amount,
                ceiling=choice.cap,
                floor=choice.floor,
                adjusted=int(amount < choice.floor),
                budget=choice.paid,
                predicted=float(choice.utility),
                states=len(boundary.fees),
                build_s=time,
                choose_s=select,
                **pair,
            ),
        )


def amendments(table, baseline, field, after):
    """All second-stage plans share a single purchased first response."""
    fees = table.price
    old = baseline.index
    loc = np.arange(table.n)
    if after.shape != field.shape or field.shape != fees.shape:
        raise ValueError("Need one forecast for every screen")
    for label in TRIGGER:
        flag = None
        if label == "answer":
            v = np.array(after, copy=True)
        elif label == "before":
            v = field - field[loc, old, None]
        elif label == "abstain":
            flag = table.unknown[loc, old]
            v = np.ones_like(field)
        else:
            v = table.grades - table.grades[loc, old, None]
        v[loc, old] = 0
        start = perf_counter()
        boundary = exact.extra(fees, baseline, v, flag)
        time = perf_counter() - start
        for pct in MORE:
            nominal = int(fees[:, 15].sum()) * pct // 100
            cap = max(nominal, baseline.paid)
            tic = perf_counter()
            choice = boundary.choose(cap - baseline.paid)
            select = perf_counter() - tic
            ref = numeric.upgrades(fees, baseline, v, pct, flag)
            pair = exact.verify(choice, ref, v)
            if pair["exact_delta"] < 0 or pair["exact_delta"] > 1e-8:
                raise ArithmeticError("Incorrect replacement choice")
            total = choice.paid + baseline.paid
            actual = effective(table, choice.index, old)
            if actual["tokens"].sum() != total or total > cap:
                raise ArithmeticError("Unpaid calls")
            yield (
                actual,
                dict(
                    label=label,
                    pct=pct,
                    nominal=nominal,
                    ceiling=cap,
                    floor=baseline.paid,
                    adjusted=int(cap != nominal),
                    budget=total,
                    predicted=float(choice.utility),
                    states=len(boundary.fees),
                    build_s=time,
                    choose_s=select,
                    **pair,
                ),
            )


def scenarios(table, estimates, planned, after):
    if set(estimates) != set(LABELS):
        raise ValueError("Missing or repeated candidate policies")
    for label in (*SCORE, ORACLE, *PROBES):
        v = table.grades if label == ORACLE else estimates[label]
        caps = (PRIMARY,) if label in PROBES else CAPS
        for _, observed, log in single(table, label, v, caps):
            yield observed, log
    for _, observed, log in single(table, "minimum", table.grades, (100,), threshold(table)):
        yield observed, log
    for chosen, observed, log in single(table, STAGE, estimates["field"], (FIRST,)):
        if not np.array_equal(planned, chosen.index):
            raise ArithmeticError("Unscheduled first answer")
        yield observed, log
        yield from amendments(table, chosen, estimates["field"], after)

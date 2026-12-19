"""Compute an exact bill that cannot be avoided if any last score could win."""

import argparse
import csv
from time import perf_counter

import numpy as np

from src.curtain import CONTRACTS, Floor, rational
from src.data import RESULTS
from src.sentry_coin import certify
from src.sentry_flow import offers
from src.sentry_value import field
from src.vertex_study import verify

from .common import write
from .sentry_stream import STREAMS, build, saved
from .shield_stream import previous
from .witness_data import read


def methods():
    for source in ("shield", "resume"):
        with (RESULTS / f"{source}_stream.csv").open() as f:
            for x in csv.DictReader(f):
                if x["name"] == "known":
                    # The count that is given to this comparator could change on modified inputs.
                    continue
                target = int(x.get("target", 5))
                yield dict(
                    source=source,
                    task=x["task"],
                    name=x["name"],
                    floor=x.get("floor", "none"),
                    contract="prefix" if target else "overall",
                    percent=target or 5,
                    measured=float(x["work"]),
                    n=int(x["n"]),
                    late=int(x["late_win_n"]),
                )


def one(task, curve, ref, panel):
    start = perf_counter()
    c = read(task, release=True)
    x, order = saved(c, "feedback", "all")
    n = c.shape[0]
    ranks = (order == x.decisions[:, [-1]]).argmax(1) + 1
    h = int((ranks > 4).sum())
    if not np.all(x.decisions[np.arange(n), ranks - 1] == x.decisions[:, -1]):
        raise ArithmeticError("Winner rank")
    if n != int(ref["n"]) or h != int(ref["late_win_n"]):
        raise ArithmeticError("Mismatched reader")
    law = certify(int(ref["stages"]), int(ref["base"]), n // 100)
    plan = field(curve, law, n)
    if abs(plan.value - float(ref["forecast"])) > 1e-7:
        raise ArithmeticError("Mismatched offers")
    earliest = offers(x.score, plan.cuts).min(1) + 1
    options = {"free": np.ones(n, int), "menu": earliest}
    settings = [(k, 5) for k in CONTRACTS] + [("prefix", t) for t in (1, 2, 10)]
    rows = []
    prices = []
    bills = {}
    for rule, first in options.items():
        for contract, target in settings:
            study = Floor(ranks, first, contract, target)
            value, p, menu = study.evaluate()
            bills[rule, contract, target] = value
            spec = dict(task=task, n=n, late=h, rule=rule, contract=contract, percent=target)
            all_count = study.aggregate(np.ones(n, bool))
            for z in menu:
                prices.append(
                    dict(
                        **spec,
                        a=z.a,
                        b=z.b,
                        good=z.good,
                        max_error_cost=z.maximum,
                        **{f"level{i + 1}": float(t) for i, t in enumerate(z.bins)},
                        lower=float(z.lower),
                        chosen=int(z is p),
                    )
                )
            rows.append(
                dict(
                    **spec,
                    a=p.a,
                    b=p.b,
                    first=study.base,
                    blocks=len(study.all.k),
                    order=study.all.k[-1],
                    early_bound=float(all_count),
                    early_only=8 - 7 * float(all_count / n),
                    total=float(value),
                    mean=float(value / n),
                    above_four=int(value > 4 * n),
                    exact=rational(value),
                )
            )
    checks = []
    for r in panel:
        if r["task"] != task:
            continue
        if n != r["n"] or h != r["late"]:
            raise ArithmeticError("Changed subgroup")
        a, b = [float(bills[k, r["contract"], r["percent"]]) for k in options]
        if max(a, b) > r["measured"] + 1e-7:
            raise ArithmeticError("Contradiction between the bound and a measured policy")
        checks.append(dict(**r, free=a, menu=b, gap=(r["measured"] - b) / n))
    print(task, n, h, len(checks), round(perf_counter() - start, 3), flush=True)
    return rows, prices, checks


def run(check):
    for file in (
        "SENTRY-PLAN",
        "SENTRY-CORE",
        "SENTRY-STREAM-PLAN",
        "SENTRY-STREAM-CODE",
        "SENTRY-STREAM",
        "WITNESS_CHOSEN",
        "WITNESS_MODELS",
        "SHIELD-PLAN",
        "SHIELD-CODE",
        "SHIELD-STREAM",
        "RESUME-PLAN",
        "RESUME-CODE",
        "RESUME-STREAM",
        "CURTAIN-PLAN",
        "CURTAIN-CODE",
    ):
        verify(file + ".sha256")
    curve = build()["feedback"]
    ref = previous()
    panel = list(methods())
    rows = []
    prices = []
    checks = []
    for task in ("RACE",) if check else STREAMS:
        a, b, c = one(task, curve, ref[task], panel)
        rows.extend(a)
        prices.extend(b)
        checks.extend(c)
    if not check:
        if len(checks) != len(panel):
            raise ArithmeticError("Missing comparisons")
        write("curtain_stream", rows)
        write("curtain_prices", prices)
        write("curtain_check", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

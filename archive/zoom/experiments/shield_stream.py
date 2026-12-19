"""Protect the hidden late-answer subgroup cumulatively on each fixed stream."""

import argparse
import csv
from time import perf_counter

import numpy as np

from src.data import RESULTS
from src.sentry_coin import D, certify
from src.sentry_flow import offers
from src.sentry_study import expectation
from src.sentry_value import field
from src.shield_flow import project, replay
from src.shield_law import GRID, LEVELS, allowance, choices, clock, rate
from src.vertex_study import verify

from .common import write
from .sentry_stream import STREAMS, build, grade, saved
from .witness_data import read


def certificates(maximum):
    rows = []
    for k in LEVELS:
        t, prob, _ = clock(k)
        for m in range(allowance(maximum, 10) + 1):
            v = rate(k, m)
            rows.append(
                dict(
                    stages=k,
                    allow=m,
                    grid=t,
                    scale=GRID,
                    bound=float(prob),
                    numerator=v,
                    denominator=D,
                    probability=v / D,
                )
            )
    return rows


def previous():
    with (RESULTS / "sentry_stream.csv").open() as f:
        return {
            r["task"]: r
            for r in csv.DictReader(f)
            if r["method"] == "feedback" and r["policy"] == "dynamic"
        }


def profile(g):
    rate_g = 0
    grid = 0
    if g.rule == "known":
        rate_g = float(g.reference.failure)
    elif g.active:
        grid, b, _ = clock(g.k)
        rate_g = float(b)
    return dict(
        name=g.name,
        rule=g.rule,
        target=g.percent if g.active else 0,
        counter=g.overall.stages,
        group_counter=g.k if g.active else 0,
        growth=g.overall.base,
        first=g.overall.rates[0],
        grid=grid,
        all_bound=float(g.overall.failure),
        late_bound=rate_g,
        joint=float(g.overall.failure) + rate_g,
    )


def one(task, curve, prior):
    start = perf_counter()
    c = read(task, release=True)
    labels, _ = c.labels()
    n = c.shape[0]
    x, order = saved(c, "feedback", "all")
    metrics, base = grade(c, labels, x, order)
    late = ~np.any(order[:, :4] == x.decisions[:, [-1]], 1)
    count = int(late.sum())
    if int(prior["late_win_n"]) != count or int(prior["n"]) != n:
        raise ArithmeticError("Different definition of late")
    law = certify(int(prior["stages"]), int(prior["base"]), n // 100)
    plan = field(curve, law, n)
    if abs(plan.value - float(prior["forecast"])) > 1e-7:
        raise ArithmeticError("Unexpected value or schedule")
    picked = offers(x.score, plan.cuts)[:, :-1]
    core = dict(work=x.costs, wrong=x.decisions != x.decisions[:, [-1]], **metrics)
    seed = 1022263 + STREAMS.index(task)
    rows = []
    draws = []
    for g in choices(law, count):
        spec = dict(task=task, n=n, **profile(g))
        out = project(picked, x.bad, late, g)
        actual, log = replay(x, plan.cuts, late, g, seed)
        if np.any(out.weights[np.arange(n), actual] <= 0):
            raise ArithmeticError("Replay path has zero probability")
        est = expectation(out.weights, core)
        if g.rule == "original":
            for k, v in est.items():
                if abs(float(prior[k]) - v) > max(1e-7, 1e-12 * abs(v)):
                    raise ArithmeticError("Did not reproduce earlier " + k)
        if spec["joint"] > 0.05 + 1e-12 or not 0 <= est["late_win_wrong"] <= est["wrong"] + 1e-8:
            raise ArithmeticError("Check probability or hidden group")
        rows.append(dict(**spec, **base, **out.expected, **est))
        draws.append(
            dict(
                **spec,
                seed=seed,
                group_size=count,
                **log,
                **{k: float(v[np.arange(n), actual].sum()) for k, v in core.items()},
            )
        )
    print(task, n, count, len(rows), round(perf_counter() - start, 3), flush=True)
    return rows, draws


def run(check):
    for file in (
        "SENTRY-PLAN",
        "SENTRY-STREAM-PLAN",
        "SENTRY-CORE",
        "SENTRY-STREAM-CODE",
        "SENTRY-STREAM",
        "WITNESS_CHOSEN",
        "WITNESS_MODELS",
        "SHIELD-PLAN",
        "SHIELD-CODE",
    ):
        verify(file + ".sha256")
    curve = build()["feedback"]
    frozen = previous()
    if sorted(frozen) != sorted(STREAMS):
        raise ArithmeticError("Unknown stream")
    items = []
    draws = []
    for task in ("RACE",) if check else STREAMS:
        a, b = one(task, curve, frozen[task])
        items.extend(a)
        draws.extend(b)
    rates = certificates(max(r["group_size"] for r in draws))
    if not check:
        write("shield_rates", rates)
        write("shield_stream", items)
        write("shield_draw", draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

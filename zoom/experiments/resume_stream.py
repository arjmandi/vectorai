"""Control the risk of delivering a different address to an unobservable subset."""

import argparse
import csv
from time import perf_counter

import numpy as np

from src.data import RESULTS
from src.resume_flow import project, replay
from src.resume_law import Policy, Rule, choices, floors
from src.sentry_coin import D, certify
from src.sentry_flow import offers
from src.sentry_study import expectation, train
from src.sentry_value import field
from src.shield_flow import project as fixed_project
from src.shield_flow import replay as fixed_replay
from src.shield_law import DELTA, Guard, allowance
from src.vertex_study import verify

from .common import write
from .sentry_stream import STREAMS, grade, saved
from .shield_stream import previous
from .witness_data import DEV, read


def history():
    data = []
    flags = []
    for task in DEV:
        x, order = saved(read(task), "feedback", task)
        data.append(x)
        flags.append(~np.any(order[:, :4] == x.decisions[:, [-1]], 1))
    return train(data), floors(data, flags)


def profiles(levels, tight):
    for g in choices():
        yield Policy(g, tight), "none", -np.inf
    for level in [dict(first=-np.inf, label="none"), *levels]:
        yield Guard(tight, "warm"), level["label"], level["first"]
        if level["label"] != "none":
            yield Policy(Rule(), tight), level["label"], level["first"]


def prior(name):
    with (RESULTS / f"shield_{name}.csv").open() as f:
        return {r["task"]: r for r in csv.DictReader(f) if r["name"] == "warm_5_2"}


def one(task, curve, levels, ref, control, realized):
    start = perf_counter()
    c = read(task, release=True)
    labels, _ = c.labels()
    n = c.shape[0]
    x, order = saved(c, "feedback", "all")
    metrics, base = grade(c, labels, x, order)
    late = ~np.any(order[:, :4] == x.decisions[:, [-1]], 1)
    count = int(late.sum())
    if int(ref["late_win_n"]) != count or int(ref["n"]) != n:
        raise ArithmeticError("Membership")
    law = certify(int(ref["stages"]), int(ref["base"]), n // 100)
    tight = certify(law.stages, law.base, law.allow, delta=DELTA)
    plan = field(curve, law, n)
    if abs(plan.value - float(ref["forecast"])) > 1e-7:
        raise ArithmeticError("Different offers")
    core = dict(work=x.costs, wrong=x.decisions != x.decisions[:, [-1]], **metrics)
    seed = 1022263 + STREAMS.index(task)
    draws = []
    rows = []
    for p, label, threshold in profiles(levels, tight):
        cuts = np.maximum(plan.cuts, threshold)
        picked = offers(x.score, cuts)[:, :-1]
        legacy = isinstance(p, Guard)
        if legacy:
            out = fixed_project(picked, x.bad, late, p)
            actual, log = fixed_replay(x, cuts, late, p, seed)
            spec = dict(
                name="warm",
                base="",
                charge="",
                constant="",
                late_bound=float(control["late_bound"]),
            )
        else:
            out = project(picked, x.bad, late, p)
            actual, log = replay(x, cuts, late, p, seed)
            g = p.group
            spec = dict(
                name=g.name,
                base=str(g.base),
                charge=g.charge,
                constant=int(g.constant),
                late_bound=float(DELTA),
            )
        if np.any(out.weights[np.arange(n), actual] <= 0):
            raise ArithmeticError("Unreachable draw")
        run = dict(
            task=task,
            n=n,
            **spec,
            floor=label,
            counter=law.stages,
            growth=law.base,
            first=tight.rates[0],
            all_bound=float(tight.failure),
        )
        if run["all_bound"] + run["late_bound"] > 0.05 + 1e-12:
            raise ArithmeticError("Joint probability")
        est = expectation(out.weights, core)
        once = {k: float(v[np.arange(n), actual].sum()) for k, v in core.items()}
        if legacy and label == "none":
            for check, computed in [(control, est), (realized, once)]:
                for k, v in computed.items():
                    if abs(float(check[k]) - v) > max(1e-7, 1e-12 * abs(v)):
                        raise ArithmeticError("Control mismatch " + k)
        rows.append(dict(**run, **base, **out.expected, **est))
        draws.append(dict(**run, seed=seed, group_size=count, **log, **once))
    print(task, n, count, len(rows), round(perf_counter() - start, 3), flush=True)
    return rows, draws


def rates(h):
    rows = []
    for g in choices():
        for m in range(allowance(h, 5) + 1):
            t = g.certificate(19 * m)
            rows.append(
                dict(
                    name=g.name,
                    base=str(g.base),
                    charge=g.charge,
                    constant=int(g.constant),
                    completed=19 * m,
                    allow=m,
                    limit=t.limit,
                    multiplier=t.multiplier,
                    check=t.check,
                    denominator=D,
                    probability=t.check / D,
                )
            )
    return rows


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
        "SHIELD-STREAM",
        "RESUME-PLAN",
        "RESUME-CODE",
    ):
        verify(file + ".sha256")
    curve, levels = history()
    ref = previous()
    control = prior("stream")
    realized = prior("draw")
    rows = []
    draws = []
    for t in ("RACE",) if check else STREAMS:
        a, b = one(t, curve, levels, ref[t], control[t], realized[t])
        rows.extend(a)
        draws.extend(b)
    table = rates(max(v["group_size"] for v in draws))
    if not check:
        write("resume_floors", levels)
        write("resume_rates", table)
        write("resume_stream", rows)
        write("resume_draw", draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

"""Exact price and coverage, then deployments paying for every visible response."""

import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.audit_order import deadlines
from src.audit_run import sample
from src.data import RESULTS
from src.finite_audit import plan
from src.stop_path import response

from .common import write
from .continue_check import check
from .continue_fit import OFFERS, ORDERS, ordered
from .continue_menu import records
from .continue_select import chosen
from .witness_data import read
from .witness_orders import expectation, required, target
from .witness_report import RISKS, TASK_ORDER, samples, seed
from .witness_report import check as verify_hashes
from .witness_select import chosen as old


def subjects(goal, picks):
    by_name = {}
    for area, values in picks[goal].items():
        for label, key in values.items():
            by_name.setdefault(key, []).append(area + "_" + label)
    return {k: "|".join(tags) for k, tags in by_name.items()}


def label(c, p, t, goal, scores, ref, grades, n):
    step = p.schedule(t)
    info = expectation(c, step, ref, plan(n, n // 100), grades if p.eligible else None)
    if not p.eligible:
        # Keep the table rectangular without evaluating answers for seed diagnostics.
        for key in (
            "em",
            "f1",
            "source",
            "supported",
            "match",
            "late_n",
            "late_f1",
            "late_source",
            "late_match",
        ):
            info[key] = np.nan
    last = required(step, ref)
    r = n // 100
    cut = np.partition(last, n - r - 1)[n - r - 1]
    observed = response(t.order, ref)["next"]
    value = np.minimum.accumulate(p.signal, axis=1)
    square = (
        np.mean((value - observed) ** 2) if np.min(value) >= 0 and np.max(value) <= 1 else np.nan
    )
    scores.append(
        dict(
            task=c.task,
            order=p.order,
            goal=goal,
            n=n,
            method=p.key,
            family=p.family,
            eligible=p.eligible,
            unseen=p.fallback,
            oracle_calls=(step <= cut).sum() / n,
            oracle_tokens=c.cost[step <= cut].sum() / n,
            square=square,
            **info,
        )
    )
    return step


def risk(c, grades, h, step, ref):
    n = len(step)
    for x in RISKS:
        info = expectation(c, step, ref, plan(n, n * x // 1000), grades)
        yield dict(**h, permille=x, **info)


def deploy(c, grades, h, step, ref):
    n = len(step)
    task, goal, key = h["task"], h["goal"], h["method"]
    rule = plan(n, n // 100)
    s = seed(task, goal, "row")
    start = clock()
    ans = check(c, key, goal, step, rule, s)
    seconds = clock() - start
    wanted = sample(rule, np.random.default_rng(s))
    late = required(step, ref)
    miss = (ref & ~ans.mask).any(1)
    np.testing.assert_array_equal(miss, late > late[wanted].max())
    choice = ans.choice
    f = grades[np.arange(n), choice]
    return dict(
        **h,
        seed=s,
        rounds=len(ans.waves),
        waves="|".join(map(str, ans.waves)),
        count=sum(ans.waves),
        tokens=c.cost[ans.mask].sum(),
        miss=miss.sum(),
        limit=rule.misses,
        changed=(choice != np.argmax(c.score, 1)).sum(),
        em=f[:, 0].mean(),
        f1=f[:, 1].mean(),
        source=f[:, 2].mean(),
        supported=f[:, 3].mean(),
        controller_seconds=seconds,
    )


def paired(task, goal, picks, trace, individual):
    # For the already-frozen controls and the new nominees every simulation calls
    # choice(n,s,replace=False) in the same order with the same seed.
    previous = old()[goal]
    field = picks[goal]["all"]["field"]
    curves = RESULTS / f"witness_draws_{task}.npz"
    with np.load(curves, allow_pickle=False) as archive:
        for other in set((previous["main"], previous["equal"], previous["single"])):
            for kind in ("cuts", "reads", "price", "omit"):
                key = f"{goal}_row_{other}_{kind}"
                trace[key] = archive[key].copy()
    methods = [z["method"] for z in individual if z["goal"] == goal]
    methods += sorted(set((previous["main"], previous["equal"], previous["single"])))
    for base in dict.fromkeys((field, picks[goal]["all"]["winner"])):
        assert base in methods
        for competitor in methods:
            if competitor == base:
                continue
            rec = dict(task=task, goal=goal, method=base, other=competitor)
            for k in ("reads", "price", "omit"):
                y = trace[f"{goal}_row_{base}_{k}"].astype(float)
                z = trace[f"{goal}_row_{competitor}_{k}"].astype(float)
                assert len(y) == len(z) == 5000
                d = z - y
                rec[k + "_saved"] = d.mean()
                rec[k + "_low"], rec[k + "_high"] = np.quantile(d, [0.025, 0.975])
                rec[k + "_win"] = (d > 0).mean()
                rec[k + "_tie"] = (d == 0).mean()
                rec[k + "_se"] = d.std(ddof=1) / np.sqrt(len(d))
            yield rec


def run(task):
    if task not in TASK_ORDER:
        raise ValueError("Check task")
    start = clock()
    c = read(task, True)
    grades, _ = c.labels()
    n = len(c.raw)
    tables = {key: [] for key in ("scores", "risk", "replay", "draw", "paired")}
    picks = chosen()
    trace = {}
    for order in ORDERS:
        t = ordered(c, "all", order)
        for goal in OFFERS:
            ref = target(c, goal)
            watch = subjects(goal, picks)
            for p in records(c, order, goal, t):
                step = label(c, p, t, goal, tables["scores"], ref, grades, n)
                if p.key not in watch:
                    continue
                header = dict(task=task, goal=goal, n=n, method=p.key, selection=watch[p.key])
                tables["risk"].extend(risk(c, grades, header, step, ref))
                tables["replay"].append(deploy(c, grades, header, step, ref))
                if p.key in picks[goal]["all"].values():
                    req = deadlines(c.path if goal == "arc" else c.path[:, :, :1], step, 1)
                    tables["draw"].append(samples(c, goal, p.key, step, req, "row", trace))
            print(task, order, goal, len(tables["scores"]), round(clock() - start, 1), flush=True)
    for goal in OFFERS:
        tables["paired"].extend(paired(task, goal, picks, trace, tables["draw"]))
        expected = set(subjects(goal, picks))
        actual = {r["method"] for r in tables["replay"] if r["goal"] == goal}
        assert actual == expected
    for name, rows in tables.items():
        write(f"continuation_{name}_{task}", rows)
    np.savez_compressed(RESULTS / f"continuation_draws_{task}.npz", **trace)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    verify_hashes()
    for task in sys.argv[1:]:
        run(task)

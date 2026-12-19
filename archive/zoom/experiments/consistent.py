"""Empirical effect and optimization price of reconciling three overlapping predictions."""

import json
import sys
import time
from itertools import product

import numpy as np
from scipy.special import expit

from src.coverage import choose
from src.data import OUT
from src.marginal_flow import Problem, operator

from .common import bootstrap, write
from .intervals import Evidence, measure
from .relic_eval import loaded

LEVEL = (1, 3, 8, 16)


def setup(name):
    d = Evidence(name)
    p, raw = loaded(name)
    cfg = json.loads((OUT / "interval_policy.json").read_text())["any"]
    mass = d.evidence(**cfg)
    b = np.concatenate([expit(raw[k]) for k in ("cover", "middle", "center")], axis=1)
    return p, mass, b


def instance(op, mass, b, alpha, known):
    a, _ = op
    return Problem(a, b, np.r_[mass.ravel() * known, 1.0 - known], alpha)


def select():
    p, prior, b = setup("val")
    configs = [dict(alpha=a, known=k) for a, k in product([0.5, 2.0, 8.0], [0.35, 0.55, 0.80])]
    steps = [1, 4, 12, 40]
    m = len(p.i)
    score = np.zeros((len(configs), len(steps), len(LEVEL)), float)
    start = time.perf_counter()
    for lo in range(0, m, 64):
        batch = np.arange(lo, min(lo + 64, m))
        work = np.zeros((len(configs), len(steps), len(batch), *prior.shape[1:]), "d")
        for r, i in enumerate(batch):
            op = operator(p.ids[i], p.n[i])
            for t, c in enumerate(configs):
                d = instance(op, prior[i], b[i], **c)
                for j, u in enumerate(d.path(max(steps), "accelerated")):
                    if j in steps:
                        work[t, steps.index(j), r] = u.probability[:-1].reshape(prior.shape[1:])
        for t in range(len(configs)):
            for h in range(len(steps)):
                a, _, _ = choose(p.ids[batch], p.n[batch, None], work[t, h], LEVEL)
                for j, k in enumerate(LEVEL):
                    x = a[:, j, :k]
                    score[t, h, j] += (
                        ((x - 2 <= p.start[batch, None]) & (p.end[batch, None] <= x + 3))
                        .any(1)
                        .sum()
                    )
        if (lo + 64) % 256 == 0:
            print("reconciled", lo + len(batch), time.perf_counter() - start, flush=True)
    records = []
    for t, c in enumerate(configs):
        for h, step in enumerate(steps):
            z = score[t, h] / m
            records.append(
                dict(
                    **c,
                    steps=step,
                    mean=z.mean(),
                    **{f"k{k}": s for k, s in zip(LEVEL, z, strict=True)},
                )
            )
    top = max(records, key=lambda u: (u["mean"], u["k8"], -u["steps"]))
    write("relic_consistency_val", records)
    print("choice", top, flush=True)
    (OUT / "relic_consistency.json").write_text(
        json.dumps({k: top[k] for k in ("alpha", "known", "steps")}, indent=2) + "\n"
    )


def evaluate():
    p, prior, b = setup("test")
    cfg = json.loads((OUT / "relic_consistency.json").read_text())
    steps = cfg.pop("steps")
    methods = ("flow", "accelerated", "local")
    budgets = (0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 64, 128)
    tables = []
    timing = []
    saved = {"prior": prior.copy(), "direct": prior * 0.0, "selected": prior * 0.0}
    bench = []
    for i in p.i:
        now = time.perf_counter_ns()
        op = operator(p.ids[i], p.n[i])
        problem = instance(op, prior[i], b[i], **cfg)
        built = (time.perf_counter_ns() - now) * 1.0e-6
        now = time.perf_counter_ns()
        resolved, work = problem.direct()
        direct = (time.perf_counter_ns() - now) * 1.0e-6
        saved["direct"][i] = resolved.probability[:-1].reshape(80, 15)
        address = op[1]
        answer = address[resolved.means[address].argmax()]
        different = int(address[b[i, address].argmax()] != answer)
        bench.append(
            dict(
                row=p.rows[i],
                setup_ms=built,
                direct_ms=direct,
                iterations=work,
                gap=resolved.gap,
                changed=different,
                prior_error=np.linalg.norm(problem.trace(np.zeros(240)).means - b[i]),
                fitted_error=np.linalg.norm(resolved.means - b[i]),
                known=1.0 - resolved.probability[-1],
            )
        )
        for method in methods:
            for j, state in enumerate(problem.path(max(budgets), method)):
                if method == "accelerated" and j == steps:
                    saved["selected"][i] = state.probability[:-1].reshape(80, 15)
                if j not in budgets:
                    continue
                pick, margin = problem.certificate(state, address)
                choice = address[state.means[address].argmax()]
                tables.append(
                    dict(
                        row=p.rows[i],
                        method=method,
                        t=j,
                        gap=state.gap,
                        change=int(choice != answer),
                        mismatch=int(pick != answer and margin > 1.0e-10),
                        certified=int(margin > 1.0e-10),
                        l1=np.abs(state.probability - resolved.probability).sum(),
                    )
                )
            now = time.perf_counter_ns()
            t = 0
            for state in problem.path(40, method):
                t += 1
                pick, margin = problem.certificate(state, address)
                if margin > 1.0e-10:
                    break
            valid = margin > 1.0e-10
            if not valid:
                exact, _ = problem.direct()
                pick = address[exact.means[address].argmax()]
            elapsed = (time.perf_counter_ns() - now) * 1.0e-6
            timing.append(
                dict(
                    row=p.rows[i],
                    method=method,
                    ms=elapsed,
                    evaluations=t,
                    missing=int(not valid),
                    mismatch=int(pick != answer),
                )
            )
    name = "relic_consistency_test"
    write(name + "_solver", bench)
    write(name + "_adaptive", timing)
    write(name + "_path", tables)
    controls = []
    for method in methods:
        v = [u for u in timing if u["method"] == method]
        print(
            method,
            "time",
            round(np.mean([r["ms"] for r in v]), 4),
            "fallback",
            sum(r["missing"] for r in v),
            "errors",
            sum(r["mismatch"] for r in v),
            flush=True,
        )
        for t in budgets:
            sub = [u for u in tables if u["method"] == method and u["t"] == t]
            controls.append(
                dict(
                    method=method,
                    t=t,
                    **{
                        k: np.mean([v[k] for v in sub])
                        for k in ("certified", "mismatch", "change", "l1", "gap")
                    },
                )
            )
    write(name + "_summary", controls)
    bits = []
    predicted = {}
    for tag, mass in saved.items():
        ids, z, cost = choose(p.ids, p.n[:, None], mass, LEVEL)
        predicted[tag] = ids
        for j, k in enumerate(LEVEL):
            full, rec, dist = measure(p, ids[:, j], k)
            ref, _, _ = measure(p, predicted["prior"][:, j], k)
            d, lo, hi = bootstrap(full - ref, p.group)
            bits.append(
                dict(
                    method=tag,
                    k=k,
                    full=full.mean(),
                    recall=rec.mean(),
                    unique=dist.mean(),
                    change=(ids[:, j] != predicted["prior"][:, j]).any(1).mean(),
                    d=d,
                    lo=lo,
                    hi=hi,
                )
            )
            print(tag, k, round(full.mean(), 4), flush=True)
    write(name, bits)
    assert not sum(r["mismatch"] for r in tables + timing)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        elif job == "test":
            evaluate()
        else:
            raise ValueError(job)

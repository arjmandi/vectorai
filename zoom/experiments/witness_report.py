"""Finite population audit tables. One result file per independent fixed workload."""

import hashlib
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from src.audit_draw import residual, simulate, summarize
from src.audit_moments import moments
from src.audit_order import deadlines
from src.data import CACHE, RESULTS, squad
from src.finite_audit import cover, plan

from .common import write
from .mrqa import data
from .witness_data import DEV, TASKS, Workload, normalize, read, table, write_npz
from .witness_fit import GOALS
from .witness_orders import evaluate, expectation, menu, nominal, outcome, target
from .witness_run import verify
from .witness_select import chosen

STRESS = ("check", "test", "adv")
RISKS = (1, 5, 10, 20, 50)
ERROR = (0, 1, 2, 4, 8)
TASK_ORDER = (*STRESS, *TASKS)
SALT = 2394201


def seed(job, goal, unit):
    return (
        SALT
        + 100_000 * TASK_ORDER.index(job)
        + 1_000 * list(GOALS).index(goal)
        + 10 * int(unit == "pair")
    )


def extra():
    """Flag every normalized overlap with an earlier collection. Retain within-task copies."""
    seen = set()
    for task in ("fit", "tune", "check", "spare", "extra", "stress", "test", "adv", *DEV, *TASKS):
        questions = data(task).qs if task in TASKS + DEV else squad(task).queries
        strings = [normalize(s) for s in questions]
        if task in TASKS:
            flags = np.asarray([s in seen for s in strings])
            write_npz(CACHE / "witness" / (task + "-overlap.npz"), mask=flags)
            print(task, int(flags.sum()), flush=True)
        seen.update(strings)


def samples(c, goal, method, step, req, how, trace):
    n, m = step.shape
    pair = how != "row"
    if pair:
        i, j = np.nonzero(step > 0)
        last = (req.exact if how == "exact" else req.conservative)[i, j]
        quota = plan(len(last), n // 100)
        pi = cover(last, step[i, j], np.arange(len(last)), quota)
        paid = np.ones(step.shape)
        paid[i, j] = pi.paid
    else:
        last = req.question
        quota = plan(n, n // 100)
        pi = cover(last, step, np.broadcast_to(np.arange(n)[:, None], step.shape), quota)
        paid = pi.paid
    risk, failure = residual(last, req.question, quota)
    if not pair:
        np.testing.assert_allclose(risk, pi.missing, atol=5e-10)
        np.testing.assert_allclose(failure, pi.failure, atol=5e-10)
    calls = paid.sum() / n
    tokens = (paid * c.cost).sum() / n
    seed_ = seed(c.task, goal, "pair" if pair else "row")
    draw = simulate(last, req.question, step, c.cost, quota, seed_, 1000 if pair else 5000, pair)
    rec = summarize(draw, n, quota)
    dollars = moments(last, req.question, step, c.cost, quota, pair)
    units = moments(last, req.question, step, np.ones_like(step), quota, pair)
    np.testing.assert_allclose(
        [dollars.mean / n, units.mean / n, units.risk_mean / n],
        [tokens, calls, risk.mean()],
        atol=1e-8,
        rtol=1e-9,
    )
    for key, expected, sd in (
        ("calls", calls, units.sd / n),
        ("tokens", tokens, dollars.sd / n),
        ("risk", risk.mean(), units.risk_sd / n),
    ):
        rec["analytic_sd_" + key] = sd
        rec["deviation_" + key] = (rec["draw_" + key] - expected) / max(
            1e-9, sd / np.sqrt(rec["mc"])
        )
    # Keep every draw, including rare outcomes. The analytical and enumerated checks
    # cover zero empirical variance as well as very small positive probabilities.
    for key in ("cuts", "reads", "price", "omit"):
        trace[f"{goal}_{how}_{method}_{key}"] = draw[key].astype(np.int32)
    return dict(
        task=c.task,
        goal=goal,
        n=n,
        method=method,
        design=how,
        units=len(last),
        sample=quota.audit,
        allowed=quota.allowed,
        limit=quota.misses,
        tail=float(quota.bound),
        calls=calls,
        tokens=tokens,
        rate=risk.mean(),
        failure=failure,
        unit_rate=pi.missing.mean(),
        unit_failure=pi.failure,
        speed=8 / calls,
        word_speed=c.cost.sum() / n / tokens,
        **rec,
    )


def base(c, goal, s, step, req, grades):
    n, m = step.shape
    k, _ = GOALS[goal]
    h = np.take_along_axis(req.target, s.order, 1)
    final = np.where(h, np.arange(m) + 1, 0).max(1)
    rank = np.argsort(s.order, axis=1)
    pos = np.sort(req.question)
    rows = []
    for depth in range(k, m + 1):
        mask = rank < depth
        rows.append((f"flat{depth}", 0, mask))
    for permille in RISKS:
        r = n * permille // 1000
        # Ideal admission with advance knowledge of the answers and no audit cost.
        rows.append(("global_oracle", permille, step <= pos[-r - 1]))
        local = np.where(final > k, final - k, 0)
        paid = final.copy()
        discard = np.argsort(-local, kind="stable")[:r]
        paid[discard] = k
        rows.append(("row_oracle", permille, rank < np.maximum(k, paid)[:, None]))
    for name, r, mask in rows:
        err = np.any(req.target & ~mask, 1)
        if name.endswith("oracle"):
            assert err.sum() <= n * r // 1000
        # The local chronological order can matter when a subset of mandatory
        # sites is allowed. All regimes here include the complete opening.
        rec = outcome(c, step, mask, grades)
        np.testing.assert_allclose(rec["match"], mask[np.arange(n), c.score.argmax(1)].mean())
        yield dict(
            task=c.task,
            goal=goal,
            n=n,
            method=s.name,
            reference=name,
            permille=r,
            calls=mask.sum() / n,
            tokens=c.cost[mask].sum() / n,
            rate=err.mean(),
            **rec,
        )


def sweep(c, goal, s, step, req, grades):
    n = len(step)
    policies = [("individual", x, d, 20) for x in RISKS for d in ERROR]
    policies.append(("six", 10, 0, 120))
    for fam, x, d, den in policies:
        rule = plan(n, n * x // 1000, d, Fraction(1, den))
        m = expectation(c, step, req.target, rule, grades)
        yield dict(task=c.task, goal=goal, n=n, method=s.name, scope=fam, permille=x, **m)


def partition(c, goal, s, step, req, grades):
    """Charge a separate audit within each contiguous window of the global hash order."""
    n, m = step.shape
    for width in (32, 128, 512, 2048, 8192, n):
        if width > n:
            continue
        chunks = []
        paid = np.zeros_like(step, "d")
        for a in range(0, n, width):
            w = slice(a, a + width)
            h = len(step[w])
            quota = plan(h, h // 100)
            pi = cover(
                req.question[w],
                step[w],
                np.broadcast_to(np.arange(h)[:, None], step[w].shape),
                quota,
            )
            paid[w] = pi.paid
            chunks.append((quota.audit, pi.missing.sum(), pi.failure))
        u = np.asarray(chunks)
        yield dict(
            task=c.task,
            goal=goal,
            n=n,
            method=s.name,
            width=width,
            groups=len(chunks),
            samples=int(u[:, 0].sum()),
            risk=u[:, 1].sum() / n,
            any_group_failure=1 - np.prod(1 - u[:, 2]),
            calls=paid.sum() / n,
            tokens=(paid * c.cost).sum() / n,
            **outcome(c, step, paid, grades),
        )


def clean(c, goal, s, step, req, grades):
    if c.task not in TASKS:
        return
    keep = ~table(CACHE / "witness" / (c.task + "-overlap.npz"))["mask"][c.idx]
    n = int(keep.sum())
    z = Workload(
        c.task,
        {k: v[keep] for k, v in c.a.items()},
        c.raw[keep],
        c.idx[keep],
        c.score[keep],
        c.path[keep],
    )
    # Deleting entire rows does not alter any local price or relative schedule position.
    stats = expectation(z, step[keep], req.target[keep], plan(n, n // 100), grades[keep])
    yield dict(task=c.task, goal=goal, n=n, method=s.name, excluded=len(keep) - n, **stats)


def assess(task):
    start = clock()
    c = read(task, release=True)
    grades, group = c.labels()
    n, m = c.shape
    assert grades.shape == (n, m, 4) and len(group) == n
    picks = chosen()
    tables = {
        k: [] for k in ("scores", "risk", "base", "draw", "replay", "windows", "clean", "facts")
    }
    trace = {}
    for goal, options in menu(c):
        k, arc = GOALS[goal]
        path = c.path if arc else c.path[:, :, :1]
        tables["scores"].extend(evaluate(c, options, goal, True))
        offer = target(c, goal)
        foot = dict(task=task, goal=goal, n=n)
        tables["facts"].append(
            dict(
                **foot,
                mean=offer.sum() / n,
                multiple=(offer.sum(1) > k).mean(),
                max_required=offer.sum(1).max(),
                groups=len(np.unique(group)),
                unequal_tokens=int((nominal(c.a) != c.cost).sum()),
                fee_gap=float((nominal(c.a) - c.cost).mean()),
                data_sha256=hashlib.sha256(c.raw.tobytes()).hexdigest(),
            )
        )
        print(task, goal, "evaluated", len(options), round(clock() - start, 1), flush=True)
        done = set()
        for role in ("main", "equal", "single", "simple", "matched"):
            name = picks[goal][role]
            if name in done:
                continue
            done.add(name)
            s = options[name]
            step = s.schedule(k)
            req = deadlines(path, step, k)
            for dst, fn in (("risk", sweep), ("base", base), ("clean", clean)):
                tables[dst].extend(fn(c, goal, s, step, req, grades))
            if role == "main":
                tables["windows"].extend(partition(c, goal, s, step, req, grades))
            if role in ("main", "equal", "single"):
                tables["draw"].append(samples(c, goal, name, step, req, "row", trace))
            if role in ("main", "equal", "single", "simple"):
                rule = plan(n, n // 100)
                rec = verify(c, s, goal, step, req, grades, rule, seed(task, goal, "row"))
                tables["replay"].append(dict(**foot, method=name, **rec))
            if name == picks[goal]["single"]:
                assert not s.variable
                rule = plan(n * (m - k), n // 100)
                for how in ("exact", "conservative"):
                    tables["draw"].append(samples(c, goal, name, step, req, how, trace))
                for how in ("wait", "shortfall", "opening"):
                    rec = verify(c, s, goal, step, req, grades, rule, seed(task, goal, "pair"), how)
                    tables["replay"].append(dict(**foot, method=name, **rec))
        report = next(
            x for x in tables["scores"] if x["goal"] == goal and x["method"] == picks[goal]["main"]
        )
        print(
            task,
            goal,
            "main",
            *(round(report[f], 6) for f in ("calls", "tokens", "rate", "failure", "f1")),
            round(clock() - start, 1),
            flush=True,
        )
    for name, rows in tables.items():
        if rows:
            write("witness_" + name + "_" + task, rows)
    np.savez_compressed(RESULTS / ("witness_draws_" + task + ".npz"), **trace)


def check():
    for path in sorted(Path(".").glob("WITNESS*.sha256")):
        for record in path.read_text().splitlines():
            h, f = record.split(None, 1)
            if hashlib.sha256(Path(f).read_bytes()).hexdigest() != h:
                raise ValueError(f)


if __name__ == "__main__":
    check()
    if sys.argv[1:] == ["overlap"]:
        extra()
    else:
        for t in sys.argv[1:]:
            if t not in TASK_ORDER:
                raise ValueError("Check task name")
            assess(t)

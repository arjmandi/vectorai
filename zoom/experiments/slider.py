"""Copy a fixed reader at a resolution chosen after a survey. Costs include the survey."""

import sys
from fractions import Fraction
from itertools import groupby
from time import perf_counter as clock

import numpy as np

from src.audit_policy import steps, trace
from src.audit_run import sample
from src.finite_audit import Plan, plan, prefix, tail
from src.slider_band import menu
from src.slider_service import PaidSlider

from .common import write
from .witness_data import read
from .witness_fetch import TASKS
from .witness_fit import model
from .witness_orders import expectation, required, target
from .witness_report import TASK_ORDER

SEED = 724832
REPS = 5000
PRICES = (1, 2, 3, 5)


def groups(deadlines):
    return np.unique(deadlines[deadlines > 0], return_counts=True)[1][::-1].tolist()


def crossings(bands, last, seed):
    """Simulate all level choices on the same samples. Order by descending deadline."""
    g = np.random.default_rng(seed)
    n = len(last)
    size = bands["exact"].audit
    order = np.argsort(-last, kind="stable")
    ranks = np.argsort(order)
    selected = np.array([g.choice(n, size, replace=False) for _ in range(REPS)])
    stats = np.sort(ranks[selected], axis=1)
    sizes = groups(last)
    records = {}
    for key, b in bands.items():
        assert b.audit == size
        corners = np.array(b.corners(sizes))
        # Sampled slot d+1 comes after corner d.
        fail = (stats[:, : len(corners)] >= corners).any(1)
        p = float(b.risk(sizes, verify=True))
        worst = float(b.risk(verify=True))
        if p > worst or (key != "isolated" and worst > 0.05):
            raise ArithmeticError("Incorrect probability")
        records[key] = dict(
            actual=p,
            worst=worst,
            breach=int(fail.sum()),
            mc=REPS,
            estimated=fail.mean(),
            seed=seed,
            positive=int((last > 0).sum()),
            blocks=len(sizes),
        )
    return records


def intervals(b, lo, hi):
    caps = range(lo, hi + 1)
    for d, group in groupby(caps, b.exceptions):
        start, *rest = group
        yield d, start, start + len(rest)


def causal(c, band, predictor, seed, rank, last, y):
    """Callbacks return exactly the requested candidates. Do not query remaining scores."""
    n = len(rank)
    seen = np.zeros_like(rank)
    index = np.arange(n)
    full = c.score.argmax(1)
    f1 = y[index, full, 1].mean()

    def pay(i, j):
        if seen[i, j].any():
            raise ArithmeticError("Double charge")
        seen[i, j] += 1
        return c.raw[i, j, :5]

    t = clock()
    live = PaidSlider(c.a, pay, band, np.random.default_rng(seed), model=predictor)
    elapsed = clock() - t
    surveyed = sample(band, np.random.default_rng(seed))
    records = []
    order = [start for _, start, _ in intervals(band, n // 100, n // 20)]
    # Start with the loose limit. Then move back over the same views in reverse.
    request = [("buy", v) for v in reversed(order)] + [("reuse", v) for v in order]
    request.append(("census", 0))
    paid = 0
    union = np.zeros_like(seen, bool)
    for phase, cap in request:
        t = clock()
        v = live.view(cap)
        elapsed += clock() - t
        d = band.exceptions(cap)
        cut = rank.max() if d < 0 else prefix(last[surveyed], d)
        expected = (rank <= cut) | surveyed[:, None]
        union |= expected
        np.testing.assert_array_equal(expected, v.mask)
        np.testing.assert_array_equal(union, seen)
        best = np.where(expected, c.score, -np.inf).argmax(1)
        np.testing.assert_array_equal(v.choice, best)
        missed = int((v.choice != full).sum())
        assert phase != "reuse" or v.acquired == paid
        assert v.acquired == sum(live.reader.waves) == seen.sum()
        score = y[index, best].mean(0)
        assert abs(f1 - score[1]) <= missed / n + 1e-10
        records.append(
            dict(
                task=c.task,
                n=n,
                phase=phase,
                cap=cap,
                d=d,
                limit=v.bound,
                draw=seed,
                sample=band.audit,
                cut=cut,
                waves=len(live.reader.waves),
                used=v.mask.sum(),
                purchased=v.acquired,
                new=v.acquired - paid,
                tokens=c.cost[union].sum(),
                failed=missed,
                over=int(missed > v.bound),
                f1=score[1],
                full_f1=f1,
                source=score[2],
                controller=elapsed,
            )
        )
        paid = v.acquired
        elapsed = 0.0
    assert (seen == 1).all()
    return records


def run(task):
    seed = SEED + TASK_ORDER.index(task)
    c = read(task, release=True)
    n = len(c.score)
    lo, hi = n // 100, n // 20
    t = clock()
    rules = menu(n)
    seconds = clock() - t
    predictor = model("later")
    survey = trace(c.a, lambda i, j: c.raw[i, j, :5], model=predictor)
    np.testing.assert_array_equal(survey.scores, c.score)
    graders = c.labels()[0]
    goal = target(c, "point")
    bills, curves = [], []
    tests = []
    for flat in (False, True):
        rank = steps(survey.order, survey.offer, 1, same=flat)
        last = required(rank, goal)
        if flat:
            bands = {"equal": rules["exact"], "exact": rules["exact"]}
        else:
            bands = rules
            tests = causal(c, bands["exact"], predictor, seed, rank, last, graders)
        checked = crossings(bands, last, seed + 2000)
        store = {}
        for key, band in bands.items():
            if key == "exact" and flat:
                continue
            rows = []
            for d, start, end in intervals(band, lo, hi):
                s = band.audit
                if d < 0:
                    p = Plan(n, start, 0, n, Fraction(0))
                else:
                    prob = tail(n, s, start + d + 1, d) if start < n - s else Fraction(0)
                    p = Plan(n, start, d, s, prob)
                if (d, start) not in store:
                    store[d, start] = expectation(c, rank, goal, p, graders)
                info = store[d, start]
                if abs(info["match"] + info["rate"] - 1) > 1e-8:
                    raise ArithmeticError("Paid schedule failed")
                rows.append(dict(task=task, n=n, policy=key, start=start, end=end, d=d, **info))
            curves.extend(rows)
            out = dict(
                task=task,
                n=n,
                sample=band.audit,
                policy=key,
                levels=len(rows),
                caps=hi - lo + 1,
                plan_seconds=seconds,
                **checked[key],
            )
            for indicator in ("calls", "tokens", "rate", "f1", "source", "late_f1"):
                out[indicator] = (
                    sum(r[indicator] * (r["end"] - r["start"] + 1) for r in rows) / out["caps"]
                )
            out["speed"] = 8 / out["calls"]
            out["token_ratio"] = rows[0]["full_tokens"] / out["tokens"]
            for pct in PRICES:
                r = next(r for r in rows if r["start"] <= n * pct // 100 <= r["end"])
                out["reads_" + str(pct)] = r["calls"]
            bills.append(out)
            print(
                task,
                key,
                len(rows),
                *(round(out[v], 5) for v in ("actual", "estimated", "calls", "f1")),
                flush=True,
            )
        if not flat:
            reference = expectation(c, rank, goal, plan(n, lo), graders)
            curves.append(
                dict(task=task, n=n, policy="previous", start=lo, end=lo, d=0, **reference)
            )
    return bills, curves, tests


def main(stage):
    names = {"check": ["check"], "test": ["test", "adv", *TASKS]}[stage]
    combined = [[], [], []]
    for name in names:
        for grow, add in zip(combined, run(name), strict=True):
            grow.extend(add)
    for output, rows in zip(("cost", "curve", "service"), combined, strict=True):
        write(f"slider_{output}_{stage}", rows)


if __name__ == "__main__":
    main(sys.argv[1])

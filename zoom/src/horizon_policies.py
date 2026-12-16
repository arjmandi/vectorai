"""Replay the price of optional work from stored full trajectories. Observe no grades at serving."""

from collections import defaultdict

import numpy as np

from .folio_score import choice
from .horizon_stats import buy, hull
from .velocity_apply import (
    RESERVES,
    STOPS,
    Outcome,
    Policy,
    bill,
    certificate,
    methods,
    optimistic,
    result,
)
from .velocity_fit import PLANS, RISKS
from .velocity_law import margin
from .velocity_order import verify
from .velocity_risk import stream
from .velocity_window import Mode, individual, rebuild

MODES = ("any", "first", "prefix")
COUNT = 2 + len(PLANS) * (8 + len(RISKS) * (12 + len(MODES) * len(RESERVES)))


def ordered(data):
    return {
        m: {k: {a: rebuild(data, Mode("ordered", m, k, a)) for a in RISKS} for k in MODES}
        for m in PLANS
    }


def in_order(q, models, tails):
    ids = np.arange(len(q.length))
    for m in PLANS:
        seq = individual(q, models[m])
        scores = seq.scores
        estimates = np.concatenate([seq.logits, q.final[:, None]], axis=1)
        for k in MODES:
            for a in RISKS:
                tail = tails[m][k][a]
                for reserve, ratio in RESERVES.items():
                    pos = stream(tail, scores, ratio)
                    verify(scores, pos)
                    stops, fees = bill(q, models[m], pos)
                    yield Outcome(
                        Policy(m, "row_" + k + "_" + reserve, 0, a),
                        estimates[ids, pos],
                        stops,
                        fees,
                        *certificate(tail, scores, pos),
                    )


def score(q, gold, hard, gates, original, extra):
    if set(gates) != set(PLANS) or len(gold) != len(q.length):
        raise ValueError("Check alternatives and question count")
    rows = []
    for group in (methods(q, gates, original), in_order(q, gates, extra)):
        for t in group:
            data = result(q, t)
            # The two archives use different dtypes. Normalize both in float64 so
            # identical teacher scores do not differ through a rounding path alone.
            stats = choice(np.asarray(t.logits, float), np.asarray(q.final, float), gold, hard)
            if data["changed"] != data["n"] - stats["same"] or data["debit"] > data["risk"] + 1e-13:
                raise ArithmeticError("Incorrect disagreement or debit")
            rows.append(dict(**data, **stats))
    if len(rows) != COUNT or len({r["name"] for r in rows}) != COUNT:
        raise ArithmeticError("Incomplete trajectory comparisons")
    return rows


def frontier(rows, budget_key="ops"):
    return {
        k: hull([(r[budget_key], r[k], r["name"]) for r in rows])
        for k in ("same", "correct", "hard_correct")
    }


def compare(q, edges):
    out = {}
    for what, suffix, denom in (
        ("same", "agreement", q["n"]),
        ("correct", "accuracy", q["n"]),
        ("hard_correct", "hard", q["hard_n"]),
    ):
        optimum = buy(edges[what], q["ops"])
        out.update(
            {
                suffix + "_left": optimum.left,
                suffix + "_right": optimum.right,
                suffix + "_weight": optimum.weight,
                suffix + "_static": optimum.success / denom if denom else "",
                suffix + "_gain": (q[what] - optimum.success) / denom if denom else "",
            }
        )
    return out


def pooled(rows, books):
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)
    if len(by) != COUNT or any(
        sorted(r["article"] for r in v) != list(range(books)) for v in by.values()
    ):
        raise ArithmeticError("A policy or article is missing")
    out = []
    for name in sorted(by):
        data = by[name]
        r = data[0]
        config = {k: r[k] for k in ("name", "method", "kind", "level", "risk")}
        if any(any(x[k] != v for k, v in config.items()) for x in data):
            raise ArithmeticError("Policy changed")
        sums = {
            k: sum(t[k] for t in data)
            for k in (
                "n",
                "exits",
                "changed",
                "correct",
                "same",
                "hard_correct",
                "hard_n",
                "ops",
                "depth",
                "lost",
                "fixed",
                *(f"at{i}" for i in STOPS),
            )
        }
        n = sums["n"]
        if sum(sums[f"at{i}"] for i in STOPS) != n:
            raise ArithmeticError("Inconsistent stop counts")
        hard = [s for s in data if s["hard_n"]]
        out.append(
            dict(
                **config,
                **sums,
                books=books,
                agreement=sums["same"] / n,
                accuracy=sums["correct"] / n,
                hard=sums["hard_correct"] / sums["hard_n"] if hard else "",
                difficult_books=len(hard),
                mean_depth=sums["depth"] / n,
                exit_fraction=sums["exits"] / n,
                story_error=sum(t["changed"] / t["n"] for t in data) / books,
                story_accuracy=sum(t["correct"] / t["n"] for t in data) / books,
                story_hard=sum(t["hard_correct"] / t["hard_n"] for t in hard) / len(hard)
                if hard
                else "",
                average_debit=sum(t["debit"] for t in data) / books,
                worst_debit=max(t["debit"] for t in data),
                **{k: sum(t[k] for t in data) / n for k in ("nll", "kl", "tv", "regret")},
            )
        )
    fixed = [x for x in out if x["kind"] == "stop"]
    if len(fixed) != len(PLANS) * 8 + 2:
        raise ArithmeticError("Incomplete fixed options")
    edges = frontier(fixed)
    total = next(r["ops"] for r in fixed if r["method"] == "full")
    for row in out:
        row.update(ratio=total / row["ops"], **compare(row, edges))
    return out, edges


def cap(q, tails):
    out = []
    total = q.length.sum()
    for a in RISKS:
        k, low = optimistic(q, tails["change"][a])
        out.append(
            dict(
                article=q.number,
                n=len(q.length),
                tokens=int(total),
                risk=a,
                max_exits=k,
                min_ops=low,
            )
        )
    return out


def profile(cohort, name):
    n = np.concatenate([q.length for q in cohort])
    y = margin(np.concatenate([q.final for q in cohort]))
    p = np.asarray([q.prefix for q in cohort])
    out = []
    for kind, values in (("story_length", p), ("question_length", n), ("final_margin", y)):
        out.append(
            dict(
                sample=name,
                variable=kind,
                n=len(values),
                mean=float(values.mean()),
                minimum=float(np.min(values)),
                maximum=float(np.max(values)),
                **{f"p{i}": float(np.quantile(values, i / 100)) for i in (5, 25, 50, 75, 95)},
            )
        )
    return out

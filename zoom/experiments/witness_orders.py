"""Freeze nested purchase orders. Rows are in hash order throughout."""

from dataclasses import dataclass

import numpy as np

from src.audit_order import needed
from src.audit_policy import initial, proposed, steps, threshold, trace
from src.finite_audit import cover, plan
from src.rank_forecast import direct, law, opening, trees

from .contest_fit import read as load_law
from .reopening import LAW
from .reopening_fit import model as old
from .witness_data import DEV
from .witness_fit import DYNAMIC, GOALS, model

GAMMA = (0.25, 0.5, 1.0)
NAMES = ("winner", "three", "path", "mass3")
SIMPLE = {"bare", "leader", "steep", "loss", "income", "rare"}
LABELS = {"point": "winner", "arc": "path", "three": "three", "arc3": "mass3"}


def nominal(a):
    # Observable length derived from tokenized document and query only.
    return np.minimum(a["question"][:, None] + a["lengths"] + 3, 384)


def fixed_models(goal, split):
    kind = LABELS[goal]
    return (
        {p + "_" + kind: old(p + "_" + kind) for p in ("blind", "response")},
        {
            "blind_" + goal: model("blind_" + goal, split),
            "response_" + goal: model("seen_" + goal, split),
        },
    )


def signals(a, first, goal, split, analytic=None):
    order = opening(a)
    out = direct(a, order, first)
    if analytic is None:
        analytic = law(a, order, first, load_law(), True)[0]
    for name in ("law_winner", "law_" + LABELS[goal]):
        point, k = LAW[name]
        out[name] = analytic[:, :, point, k]
    earlier, fresh = fixed_models(goal, split)
    out.update({"old_" + k: v for k, v in trees(a, order, first, earlier).items()})
    out.update({"multi_" + k: v for k, v in trees(a, order, first, fresh).items()})
    current = a["prior"][np.arange(len(order)), order[:, 0]] + 1.5 * (
        first[:, 2] - 0.5 * first[:, 3]
    )
    for gamma in GAMMA:
        out[f"simple_{gamma:g}"] = threshold(a, current, gamma)
    out["cheap"] = initial(a)
    return out


@dataclass
class Sequence:
    name: str
    order: np.ndarray
    offer: np.ndarray
    family: str
    variable: bool
    same: bool = False

    def schedule(self, k):
        return steps(self.order, self.offer, k, self.same)


def dynamic(c, split):
    paths = {}
    for name in (*DYNAMIC, *GAMMA):

        def answer(i, j, c=c):
            return c.raw[i, j, :5]

        rule = {"model": model(name, split)} if isinstance(name, str) else {"gamma": name}
        t = trace(c.a, answer, **rule)
        np.testing.assert_array_equal(t.scores, c.score)
        family = "feedback" if isinstance(name, str) else "simple"
        key = "feedback_" + str(name)
        paths[key] = Sequence(key, t.order, t.offer, family, True)
    return paths


def menu(c):
    split = c.task if c.task in DEV else "all"
    a = c.a
    initial_ = opening(a)
    first = initial_[:, 0]
    row = np.arange(len(first))
    response = c.raw[row, first, :5]
    paths = dynamic(c, split)
    chance = law(a, initial_, response, load_law(), True)[0]
    fee = nominal(a)
    for goal in GOALS:
        raw = np.broadcast_to(np.arange(8), c.shape)
        options = {
            **paths,
            "equal_source": Sequence("equal_source", raw, -raw, "equal", False, True),
        }
        for name, y in signals(a, response, goal, split, chance).items():
            group = (
                "simple"
                if name in SIMPLE or name.startswith("simple_") or name == "cheap"
                else "trained"
            )
            probability = np.exp(np.clip(y, -70, 70)) if name == "cheap" else y
            for suffix, score in (("", y), ("_per_word", probability / fee)):
                order, z = proposed(score, first)
                key = name + suffix
                options[key] = Sequence(key, order, z, group, False)
        for key, base in list(options.items()):
            if base.same:
                continue
            label = "equal_" + key
            options[label] = Sequence(label, base.order, base.offer, "equal", base.variable, True)
        yield goal, options


def target(c, goal):
    k, arc = GOALS[goal]
    return needed(c.path if arc else c.path[:, :, :1], k)


def required(step, all_):
    return np.where(all_, step, 0).max(1)


def expectation(c, step, all_, p, grades=None):
    r = required(step, all_)
    n = c.shape[0]
    who = np.broadcast_to(np.arange(n)[:, None], step.shape)
    work = cover(r, step, who, p)
    charge = work.paid.sum() / n
    tokens = (work.paid * c.cost).sum() / n
    rec = dict(
        calls=charge,
        tokens=tokens,
        rate=work.missing.mean(),
        failure=work.failure,
        bound=float(p.bound),
        sample=p.audit,
        limit=p.misses,
        allowed=p.allowed,
        full_tokens=c.cost.sum() / n,
        speed=8.0 / charge,
        word_speed=c.cost.sum() / n / tokens,
        q025=work.quantiles[0],
        median=work.quantiles[1],
        q95=work.quantiles[2],
        q975=work.quantiles[3],
    )
    if grades is not None:
        rec.update(outcome(c, step, work.paid, grades))
    return rec


def outcome(c, step, paid, grades):
    # Telescoping along each question's local sequence. Simultaneous sites
    # have equal purchase probability, so any internal ordering gives the same mean.
    n, m = step.shape
    i = np.arange(n)
    order = np.argsort(step, axis=1, kind="stable")
    at = np.zeros(n, "i")
    sums = np.zeros((n, 5), "d")
    prev = np.zeros_like(sums)
    full = np.argmax(c.score, axis=1)
    for h in range(m):
        pos = order[:, h]
        better = (c.score[i, pos] > c.score[i, at]) | (
            (c.score[i, pos] == c.score[i, at]) & (pos < at)
        )
        at = pos if h == 0 else np.where(better, pos, at)
        now = np.column_stack([grades[i, at], at == full])
        sums += (now - prev) * paid[i, pos, None]
        prev = now
    assert np.array_equal(at, full)
    source = grades[:, :, 2] > 0
    late = ~source[:, :4].any(1) & source[:, 4:].any(1)
    names = ("em", "f1", "source", "supported", "match")
    v = dict(zip(names, sums.mean(0), strict=True))
    v["late_n"] = int(late.sum())
    for name, j in zip(("late_f1", "late_source", "late_match"), (1, 2, 4), strict=True):
        v[name] = sums[late, j].mean() if late.any() else np.nan
    return v


def evaluate(c, options, goal, more=True):
    k, _ = GOALS[goal]
    n = len(c.raw)
    ref = target(c, goal)
    policy = plan(n, n // 100)
    grades = c.labels()[0] if more else None
    for name, s in options.items():
        step = s.schedule(k)
        stats = expectation(c, step, ref, policy, grades)
        if goal == "point" and grades is not None:
            np.testing.assert_allclose(1.0 - stats["match"], stats["rate"], atol=2e-10)
        yield dict(
            task=c.task, goal=goal, n=n, method=name, kind=s.family, feedback=s.variable, **stats
        )

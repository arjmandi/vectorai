"""Price checked releases in arrival order. All candidate scores come from frozen replies."""

import csv
from time import perf_counter

import numpy as np

from src.audit_policy import candidate, proposed, threshold, trace
from src.audit_run import Reader, panels
from src.data import RESULTS
from src.rank_forecast import opening
from src.sentry_study import Path, evaluate, plans, train
from src.vertex_study import verify

from .common import write
from .witness_data import DEV, TASKS, read
from .witness_fit import model

METHODS = {"feedback": "feedback_later", "simple": "simple_0.5", "depth": "equal_feedback_later"}
STREAMS = (*TASKS, "test", "adv")
SEED = 912274


def saved(c, name, split):
    """Offer the next candidate from visible observations only."""
    a = c.a
    n, m = c.shape
    if m != 8:
        raise ArithmeticError("Wrong number of proposals")
    rows = np.arange(n)
    if name == "simple":
        first = opening(a)[:, 0]
        v = threshold(a, c.score[rows, first], 0.5)
        order, z = proposed(v, first)
    elif name in ("feedback", "depth"):
        t = trace(a, lambda i, j: c.raw[i, j, :5], model=model("later", split))
        order, z = t.order, t.offer
        if not np.array_equal(t.scores, c.score):
            raise ArithmeticError("Inconsistent teacher arithmetic")
    else:
        raise ValueError("Check signal")
    winners = np.empty((n, m), int)
    paid = np.full((n, m), -np.inf)
    for h in range(m):
        pos = order[:, h]
        paid[rows, pos] = c.score[rows, pos]
        winners[:, h] = paid.argmax(1)
    if np.any(np.diff(z[:, 1:], axis=1) > 0) or not np.array_equal(c.score, paid):
        raise ArithmeticError("Incomplete history or order changed")
    path = Path(-z[:, 1:], winners, np.broadcast_to(np.arange(1, m + 1), (n, m)))
    return (path.depths() if name == "depth" else path), order


def grade(c, labels, path, order):
    n, m = c.shape
    rows = np.arange(n)[:, None]
    actual = labels[rows, path.decisions]
    source = labels[:, :, 2] > 0
    late = ~source[:, :4].any(1) & source[:, 4:].any(1)
    marked = source[np.arange(n), path.decisions[:, -1]]
    late_win = ~np.any(order[:, :4] == path.decisions[:, [-1]], 1)
    tok = np.take_along_axis(c.cost, order, axis=1).cumsum(1)
    names = ("em", "f1", "source", "supported")
    columns = dict(tokens=tok, **{k: actual[:, :, i] for i, k in enumerate(names)})
    wrong = path.decisions != path.decisions[:, [-1]]
    fields = dict(late=late, late_win=late_win)
    for name, pick in fields.items():
        columns[name + "_f1"] = actual[:, :, 1] * pick[:, None]
        columns[name + "_wrong"] = wrong * pick[:, None]
    base = dict(
        full_tokens=int(tok[:, -1].sum()),
        full_marked=int(marked.sum()),
        **{name + "_n": int(pick.sum()) for name, pick in fields.items()},
        **{"full_" + k: float(v[:, -1].sum()) for k, v in columns.items() if k != "tokens"},
    )
    return columns, base


def confirm(c, name, path, plan, actual, seed):
    """Independently replay only the requested observations at the realized thresholds."""
    n, m = c.shape
    original = c.a
    ledger = Reader(original, lambda i, j: c.raw[i, j, :5])
    gate = model("later", "all") if name != "simple" else None
    row = np.arange(n)
    first = opening(original)[:, 0]
    no_offer = actual.stage == plan.law.stages
    cuts = np.full(n, np.inf)
    ids = row[~no_offer]
    cuts[ids] = plan.cuts[ids, actual.stage[ids]]
    ledger.request(row, first)
    current = np.full(n, -1)
    priority = np.full((n, m), np.inf)
    active = row.copy()
    for d in range(1, m):
        seen = np.where(ledger.mask, ledger.scores(), -np.inf)
        winner = seen.argmax(1)
        ix = active[winner[active] != current[active]]
        current[ix] = winner[ix]
        if len(ix):
            x = panels(original, ix)
            if name == "simple":
                if d == 1:
                    priority[ix] = threshold(x, seen[ix, winner[ix]], 0.5)
            else:
                q = candidate(x, winner[ix], ledger.paid[ix, winner[ix]], gate)
                priority[ix] = np.minimum(priority[ix], q)
        v = np.where(ledger.mask[active], -np.inf, priority[active])
        purchase = v.argmax(1)
        signal = (
            np.full(len(active), d - 1) if name == "depth" else -v[np.arange(len(active)), purchase]
        )
        more = signal < cuts[active]
        active = active[more]
        if not len(active):
            break
        ledger.request(active, purchase[more])
    before = ledger.report(0)
    if not np.array_equal(ledger.mask.sum(1), actual.offered + 1) or not np.array_equal(
        before.choice, path.decisions[row, actual.offered]
    ):
        raise ArithmeticError("Offer changed when unrevealed answers were withheld")
    rates = np.r_[plan.law.rates, 0]
    checks = np.random.default_rng(seed).integers(plan.law.denominator, size=n)
    audit = (actual.offered < m - 1) & (checks < rates[actual.stage])
    ledger.apply(np.broadcast_to(audit[:, None], c.shape))
    final = ledger.report(0)
    observed = audit & (before.choice != final.choice)
    if (
        not np.array_equal(ledger.mask.sum(1), actual.completed + 1)
        or not np.array_equal(final.choice, path.decisions[row, actual.completed])
        or actual.audits != audit.sum()
        or actual.catches != observed.sum()
        or not np.array_equal(actual.stage, np.r_[0, np.cumsum(observed)[:-1]])
    ):
        raise ArithmeticError("Live routing does not match replayed state")
    return int(ledger.mask.sum()), int((ledger.mask * c.cost).sum())


def controls(task, method):
    with (RESULTS / f"witness_scores_{task}.csv").open() as f:
        (r,) = [
            z for z in csv.DictReader(f) if z["goal"] == "point" and z["method"] == METHODS[method]
        ]
    return {"survey_" + key: float(r[key]) for key in ("calls", "tokens", "rate", "failure", "f1")}


def build():
    raw = {name: [] for name in METHODS}
    for t in DEV:
        c = read(t)
        for k in ("feedback", "simple"):
            x, _ = saved(c, k, t)
            raw[k].append(x)
            if k == "feedback":
                raw["depth"].append(x.depths())
    return {k: train(v) for k, v in raw.items()}


def evaluate_stream(task, curves):
    t0 = perf_counter()
    c = read(task, release=True)
    labels, _ = c.labels()
    n = c.shape[0]
    rows = []
    probabilities = []
    checks = []
    for name in METHODS:
        start = perf_counter()
        x, order = saved(c, name, "all")
        metrics, base = grade(c, labels, x, order)
        prep = perf_counter()
        curve = curves[name]
        options, variants = plans(curve, n, name == "feedback")
        took = perf_counter()
        probabilities.extend(dict(task=task, method=name, n=n, **v) for v in variants)
        seed = SEED + STREAMS.index(task)
        prev = controls(task, name)
        for line, actual in evaluate(x, options, seed, metrics):
            if line["policy"] == "dynamic":
                work, tokens = confirm(c, name, x, options["dynamic"], actual, seed)
                if line["realized_work"] != work or line["realized_tokens"] != tokens:
                    raise ArithmeticError("Incorrect live charge")
                checks.append(
                    dict(
                        task=task,
                        method=name,
                        n=n,
                        seed=seed,
                        work=work,
                        tokens=tokens,
                        thresholds=len(curve.cut),
                        undominated=len(curve.tradeoff().cut),
                        hull=len(curve.upper().cut),
                        training=curve.n,
                        prep_s=prep - start,
                        plan_s=took - prep,
                    )
                )
            rows.append(dict(task=task, method=name, **line, **base, **prev))
        print(task, name, n, round(perf_counter() - t0, 3), flush=True)
    return rows, probabilities, checks


def run(check=False):
    for file in (
        "SENTRY-PLAN",
        "SENTRY-STREAM-PLAN",
        "SENTRY-CORE",
        "SENTRY-STREAM-CODE",
        "WITNESS_CHOSEN",
        "WITNESS_MODELS",
        "WITNESS_FIT",
    ):
        verify(file + ".sha256")
    curves = build()
    batches = [evaluate_stream(task, curves) for task in (("RACE",) if check else STREAMS)]
    for name, tables in zip(("stream", "rates", "check"), zip(*batches, strict=True), strict=True):
        if not check:
            write("sentry_" + name, [r for part in tables for r in part])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

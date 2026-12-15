"""Verify and time conditional evaluation of a matched whole-display predictor."""

import json
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.edit_screen import screen
from src.revision import adaptive, changes, price

from .common import write
from .edit_build import available
from .edit_fit import NODES
from .edit_scores import Predictor, predictions
from .edit_select import BASIS
from .ladder_data import MAIN, NEW, VALID
from .ladder_report import resample

CLOCK = ("direct", "full", "step32", "step128", "screen")


def members(center):
    if center == "ensemble":
        return NODES
    if center not in NODES:
        raise ValueError(f"Unknown trained state scorer {center}")
    return (center,)


def combine(forecasts, center):
    if center == "ensemble":
        return [np.mean([forecasts[k][j] for k in NODES], axis=0) for j in range(3)]
    return forecasts[center]


def read_states(row, predictor, center):
    bank = {}
    for arm in members(center):
        bank[arm] = []
        for j, z in enumerate(row.states):
            v = z.x
            if arm == "center":
                v = v - v.mean(0)
            bank[arm].append(predictor.evaluate(arm, j, v))
    return combine(bank, center)


def meter(row, param, predictor, kind):
    now = time.perf_counter
    t0 = now()
    center = param["center"]
    head = param["head"]
    factor = param["factor"]
    w, r = param["weights"], param["radii"]
    levels = row.states
    base = read_states(row, predictor, center)
    t1 = now()
    n = sum(len(v.overlap) for v in levels)
    pure = 0.0
    calls = 0
    observed = [np.zeros(len(z.overlap), bool) for z in levels]

    def ask(j, indices):
        nonlocal pure, calls
        t = now()
        if observed[j][indices].any():
            raise ArithmeticError("Paid twice for an edge")
        observed[j][indices] = True
        d = predictor.edits(head, j, levels[j], indices)
        pure += now() - t
        calls += 1
        return d

    batches = 0
    full = None
    if kind == "direct":
        answer = price(row.paths, base, w)
    elif kind == "full":
        value = [ask(j, np.arange(len(z.overlap))) for j, z in enumerate(levels)]
        full = changes(levels, base, value, r, factor)
        answer = price(row.paths, full, w)
        batches = 1
    else:
        if kind == "screen":
            got = screen(levels, row.paths, base, w, factor, r, ask)
        else:
            got = adaptive(levels, row.paths, base, w, factor, r, ask, batch=int(kind[4:]))
        answer = got.winner
        batches = got.steps
        assert all(np.array_equal(a, b) for a, b in zip(got.paid, observed, strict=True))
    t2 = now()
    count = sum(a.sum() for a in observed)
    stats = dict(
        method=kind,
        n=n,
        edges=count,
        fraction=count / max(1, n),
        calls=calls,
        batches=batches,
        none=int(count == 0),
        all_paid=int(count == n),
        direct=t1 - t0,
        changes=pure,
        overhead=t2 - t1 - pure,
        total=t2 - t0,
    )
    return answer, full, stats


def curve(row, scores, grid):
    head = grid[0]["head"]
    value = scores[head]
    base = combine(scores, grid[0]["center"])
    result = []
    for param in grid:
        f = param["factor"]
        r = param["radii"]
        w = param["weights"]
        ref = changes(row.states, base, value, r, f)
        best = price(row.paths, ref, w)
        current = price(row.paths, base, w)
        scores = [u * v for u, v in zip(ref, w, strict=True)]
        for kind, batch, tol in (("screen", 0, 0.0), ("step", 128, 0.0), ("tolerant", 128, 0.003)):

            def get(j, ids):
                return value[j][ids]

            if kind == "screen":
                trial = screen(row.states, row.paths, base, w, f, r, get)
            else:
                trial = adaptive(row.states, row.paths, base, w, f, r, get, batch=batch, slack=tol)
            loss = row.paths.value(scores, best) - row.paths.value(scores, trial.winner)
            if loss > tol + 1.0e-9 or (not tol and best != trial.winner):
                raise ArithmeticError("An exact or tolerant decision failed")
            result.append(
                dict(
                    radius=r[0],
                    method=kind,
                    tolerance=tol,
                    n=sum(map(len, value)),
                    edges=sum(m.sum() for m in trial.paid),
                    batches=trial.steps,
                    delta=int(best != trial.winner),
                    loss=loss,
                    from_center=int(current != best),
                )
            )
    return result


def summarize(phase):
    d = pd.read_csv(RESULTS / f"edit_cost_{phase}.csv")
    c = pd.read_csv(RESULTS / f"edit_radius_{phase}.csv")
    total = []
    pairs = []
    sweep = []
    for scope, parts in (
        [("dev", VALID)] if phase == "pilot" else [("main", MAIN), ("transfer", NEW[-1:])]
    ):
        x = d[d.part.isin(parts)]
        pick = x[x.method == "full"].set_index("id")
        weights = resample(pick.index)
        for label in CLOCK:
            a = x[x.method == label].set_index("id").loc[pick.index]
            total.append(
                dict(
                    group=scope,
                    method=label,
                    papers=len(a),
                    observed=a.edges.sum(),
                    possible=a.n.sum(),
                    fraction=a.edges.sum() / a.n.sum(),
                    unchanged=(a.delta == 0).sum(),
                    skipped=a.none.sum(),
                    all_paid=a.all_paid.sum(),
                    maximum=a.loss.max(),
                    batches=a.batches.mean(),
                    calls=a.calls.mean(),
                    direct=a.direct.sum(),
                    changes=a.changes.sum(),
                    overhead=a.overhead.sum(),
                    total=a.total.sum(),
                    p95=a.total.quantile(0.95),
                )
            )
            if label != "full":
                for metric in ("total", "changes"):
                    if metric == "changes" and label == "direct":
                        continue
                    a_s = a[metric].values
                    p_s = pick[metric].values
                    if a_s.sum() == 0:
                        continue
                    low, high = np.quantile(
                        (weights @ p_s) / np.maximum(1.0e-15, weights @ a_s), [0.025, 0.975]
                    )
                    pairs.append(
                        dict(
                            group=scope,
                            method=label,
                            metric=metric,
                            full_time=p_s.sum(),
                            time=a_s.sum(),
                            ratio=p_s.sum() / a_s.sum(),
                            lo=low,
                            hi=high,
                        )
                    )
        for (r, method), v in c[c.part.isin(parts)].groupby(["radius", "method"]):
            sweep.append(
                dict(
                    group=scope,
                    radius=r,
                    method=method,
                    papers=len(v),
                    observed=v.edges.sum(),
                    possible=v.n.sum(),
                    fraction=v.edges.sum() / v.n.sum(),
                    none=(v.edges == 0).sum(),
                    changed=v.delta.sum(),
                    from_center=v.from_center.sum(),
                    maximum=v.loss.max(),
                    loss=v.loss.mean(),
                    batches=v.batches.mean(),
                )
            )
    write("edit_cost_" + phase + "_summary", total)
    write("edit_cost_" + phase + "_diff", pairs)
    write("edit_radius_" + phase + "_summary", sweep)


def run(phase):
    params = json.loads(BASIS.read_text())
    par = params["compact"]
    net = Predictor([*members(par["center"]), par["head"]])
    rng = np.random.default_rng(76323)
    warm = next(available(VALID))
    for k in CLOCK:
        meter(warm, par, net, k)
    log = []
    more = []
    t = time.perf_counter()
    parts = VALID[:1] if phase == "pilot" else NEW
    for part in parts:
        for record, (ident, pred) in zip(available([part]), predictions(part), strict=True):
            if record.identifier != ident:
                raise ValueError("Check sequence")
            for live, cached in zip(
                read_states(record, net, par["center"]), combine(pred, par["center"]), strict=True
            ):
                np.testing.assert_allclose(live, cached, rtol=0.0, atol=1.0e-10)
            tag = dict(part=part, id=ident, index=record.i)
            m = {clock: meter(record, par, net, clock) for clock in rng.permutation(CLOCK).tolist()}
            best, ref, _ = m["full"]
            scores = [s * w for s, w in zip(ref, par["weights"], strict=True)]
            for k, (ans, _, stats) in m.items():
                delta = int(best != ans)
                loss = record.paths.value(scores, best) - record.paths.value(scores, ans)
                if delta and k != "direct":
                    raise ArithmeticError(f"Unmatched outputs for {k} on {part} {record.i}")
                log.append(dict(**tag, **stats, delta=delta, loss=loss))
            more.extend(dict(**tag, **z) for z in curve(record, pred, params["grid"]))
            if record.i % 48 == 0:
                print(part, record.i, round(time.perf_counter() - t, 1), flush=True)
            if phase == "pilot" and record.i == 23:
                break
    write("edit_cost_" + phase, log)
    write("edit_radius_" + phase, more)
    summarize(phase)


if __name__ == "__main__":
    for job in ("pilot", "test"):
        run(job)

"""Price all 32 candidates. Compare quadrature, exact endpoint differences and ranking."""

import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import buy
from src.discount_curve import expected
from src.nano_order import NAMES
from src.review_gradient import diagonal, evaluate, opening

from .access_eval import load
from .common import write
from .forum_cases import Grade, Input
from .forum_index import DEV, TEST


def recompute(p, a, b, x):
    """Absorb the option to skip into the response alphabet of every site."""
    m = p.shape[1] - 1

    def answer(z):
        off = np.column_stack((1 - z,))  # one chance of no observation per site
        law = np.column_stack((off, z[:, None] * a))
        alt = np.column_stack((off, z[:, None] * b))
        return expected(p, law, alt, [m])[:, 0]

    value = answer(x)
    g = np.empty((len(p), m))
    for j in range(m):
        u = x.copy()
        u[j] = 1
        g[:, j] = answer(u)
        u[j] = 0
        g[:, j] -= answer(u)
    return value, g


def timed(call):
    t = clock()
    x = call()
    return x, clock() - t


def speed(name, p, a, b):
    # Same deterministic 12 queries per task. Mix interior and deterministic probabilities.
    m = p.shape[1] - 1
    p = p[:12]
    rng = np.random.default_rng(746)
    for rule in ("mixed", "zero", "half"):
        z = np.zeros(m) if rule == "zero" else np.full(m, 0.5)
        if rule == "mixed":
            z = rng.uniform(size=m)
            z[:3] = [0.0, 1.0, 0.5]
        for j in range(3):
            ops = ["reference", "sweep"] if j % 2 == 0 else ["sweep", "reference"]
            cases = {}
            for op in ops:
                if op == "reference":
                    t = clock()
                    v, g = recompute(p, a, b, z)
                    cases[op] = clock() - t
                else:
                    t = clock()
                    u, h = evaluate(p, a, b, z[None])
                    cases[op] = clock() - t
            drift = np.max(np.abs(u[:, 0] - v))
            err = np.max(np.abs(h[:, 0] - g))
            assert max(err, drift) < 1e-10
            direct = direct_err = np.nan
            if rule == "zero":
                res, direct = timed(lambda: opening(p, a, b))
                direct_err = np.max(abs(g - res))
                assert direct_err < 1e-10
            yield dict(
                name=name,
                rule=rule,
                rep=j,
                n=len(p),
                recomputations=1 + 2 * m,
                **cases,
                direct=direct,
                speed=cases["reference"] / cases["sweep"],
                max_value_error=drift,
                max_error=err,
                opening_error=direct_err,
            )


def purchase(stage, x, policy, rate):
    paid, response, _ = buy(stage, policy, 0.5, lambda m: x.full[m], np.maximum(0.0, rate))
    order = stage.order(response, paid, policy.law, policy.readout)
    return paid, order


def stage_mesh(stage, x, g, policy):
    law = policy.law
    assert policy.waves == 1 and law == "pooled"
    p = stage.p
    m = p.shape[1] - 1
    a, b = stage.law(law)
    ends = expected(p, a, b, [0, m])
    increase = ends[:, 1] - ends[:, 0]
    truth, baseline = timed(lambda: diagonal(p, a, b))
    paid, order = purchase(stage, x, policy, truth)

    def measured(key, n, v, elapsed):
        t = clock()
        seen, o = purchase(stage, x, policy, v)
        rest = clock() - t
        values = g.evaluate(o[:, None, :])[:, 0]
        u = np.abs(truth - v)
        err = np.abs(v.sum(axis=1) - increase)
        changed = seen != paid
        return dict(
            task=x.name,
            measure=key,
            nodes=n,
            queries=len(p),
            gradient_s=elapsed,
            choose_s=rest,
            max_error=u.max(),
            mae=u.mean(),
            eff_max=err.max(),
            eff_mean=err.mean(),
            changed=changed.any(1).sum(),
            purchases=changed.sum(),
            orders=(o != order).any(1).sum(),
            winners=(o[:, 0] != order[:, 0]).sum(),
            mean_calls=seen.sum(1).mean(),
            tokens=(stage.fee * seen).sum(1).mean(),
            **dict(zip(NAMES, values.mean(0), strict=True)),
        )

    yield measured("gauss", 16, truth, baseline)
    if np.max(abs(truth.sum(axis=1) - increase)) > 1e-10:
        raise ArithmeticError("Efficiency drift")
    for k in (1, 2, 4, 8):
        v, elapsed = timed(lambda k=k: diagonal(p, a, b, k))
        yield measured("gauss", k, v, elapsed)
        points = np.broadcast_to(np.arange(k)[:, None] / k, (k, m))
        e, t = timed(lambda points=points: evaluate(p, a, b, points)[1].mean(1))
        yield measured("euler", k, e, t)
    for kind in (np.float32, np.float16):
        v, t = timed(lambda kind=kind: truth.astype(kind).astype(float))
        yield measured("round", 8 * np.dtype(kind).itemsize, v, baseline + t)
    v, t = timed(lambda: opening(p, a, b))
    yield measured("opening", 1, v, t)
    v, t = timed(lambda: stage.bids("prior", law))
    yield measured("prior", 0, v, t)


def run(phase):
    net, rules = load()
    timing = []
    records = []
    for name in DEV[:1] if phase == "pilot" else TEST:
        t = clock()
        x = Input.read(name)
        g = Grade.read(x, release_test=phase == "test")
        stage = net.stage(x.ids, x.positions, x.bcost)
        timing.extend(speed(name, stage.p, *stage.law("pooled")))
        records.extend(stage_mesh(stage, x, g, rules["gradient"]))
        print(name, len(timing), len(records), round(clock() - t, 1), flush=True)
    prefix = "gradient_mesh_" + phase
    write(prefix + "_timing", timing)
    write(prefix + "_tasks", records)
    items = []
    for (key, n), v in pd.DataFrame(records).groupby(["measure", "nodes"]):
        row = {"measure": key, "nodes": n, "tasks": len(v)}
        for k in v.columns[3:]:
            if k in ("mae", "eff_mean"):
                value = np.average(v[k], weights=v.queries)
            elif k in (*NAMES, "mean_calls", "tokens"):
                value = v[k].mean()
            elif k in ("max_error", "eff_max"):
                value = v[k].max()
            else:
                value = v[k].sum()
            row[k] = value
        items.append(row)
        print(
            key, n, round(row["gradient_s"], 4), row["changed"], round(row[NAMES[0]], 7), flush=True
        )
    write(prefix, items)


if __name__ == "__main__":
    if sys.argv[1] not in ("pilot", "test"):
        raise ValueError("pilot or test")
    run(sys.argv[1])

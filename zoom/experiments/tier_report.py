"""Accuracy, numerical refinements and receipt certificates with compiled two-level laws."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import blocks, choose, invoice
from src.brush import Artist
from src.data import RESULTS
from src.flip_price import crossing
from src.purchase_cert import certify
from src.tier_field import TierField, project, repair, risky

from .access_eval import load
from .brush_labels import CACHE, DEST
from .common import write
from .forum_cases import Grade, Input
from .forum_index import TEST
from .gradient_mesh import purchase
from .tier_cases import OUT, PROBES

SCALES = [1e-8, 1e-5, 1e-3, 1e-2, 0.05, 0.1, 0.25]
TRIALS = ("network", "tier", "hazard", "hybrid", "always", "prior", "project")


def inputs(name):
    with np.load(CACHE / f"{name}.npz") as f:
        return f["p"], f["y"], f["probe"]


def routed(mode, p, table, artist, obs, rate):
    def unused():
        return np.zeros(len(p), bool)

    match mode:
        case "network":
            return artist.draw(p).integral(), unused(), unused()
        case "prior":
            return p[:, :-1] * rate, unused(), unused()
        case "always":
            return crossing(p, *obs), unused(), ~unused()
        case "project":
            return table.estimate(p)[0], ~unused(), unused()
        case "tier":
            return repair(p, artist, obs, table, route=False)
        case "hazard":
            return repair(p, artist, obs)
        case "hybrid":
            return repair(p, artist, obs, table)
        case _:
            raise ValueError(mode)


def certificate(src, p, fee, table, art, obs):
    y, lo, hi = table.bounds(p)
    estimate = y if src == "project" else art.draw(p).integral()
    cost = fee**0.5
    cap = invoice(fee, 0.5)
    opened = np.zeros(len(p), bool)
    paid = np.zeros_like(fee, bool)
    original = np.zeros_like(paid)
    rounds = []
    exposed = 0
    for j, s in enumerate(blocks(len(p))):

        def oracle(idx, s=s):
            value = crossing(p[s][idx], *obs)
            return np.maximum(value, 0.0) / cost[s][idx]

        a = certify(estimate[s] / cost[s], lo[s] / cost[s], hi[s] / cost[s], fee[s], cap[j], oracle)
        paid[s] = a.paid
        original[s] = a.original
        opened[s] = a.opened
        rounds.append(a.rounds)
        exposed += a.exposed
    return (
        paid,
        opened,
        original,
        dict(
            queues=len(rounds),
            max_rounds=max(rounds),
            rounds=sum(rounds),
            independent=rounds.count(0),
            exposed=exposed,
        ),
    )


def verify(p, w, t, p0):
    failed = (abs(w - p0) > t + 1.0e-10).sum()
    assert not failed
    assert np.min(w) > -1.0e-10 and np.max(w - p[:, :-1]) < 1.0e-10


def enclosures(name, p, y, probe, curve, table, obs):
    q = project(p)
    eq = q.distance < 1.0e-13
    z = table.predict(q)
    r = curve.predict(q, curve=True)
    e = q.distance
    # Distinct claims for each component and for the final total, not a component sum bound.
    checks = dict(
        integral=abs(z - y).max(1), rate=abs(r - probe).max((1, 2)), total=abs(z.sum(1) - y.sum(1))
    )
    row = dict(
        name=name,
        n=len(p),
        ties=eq.sum(),
        hazards=risky(p).sum(),
        median=np.median(e),
        maximum=e.max(),
        outside=((z > p[:, :-1] + 1.0e-10) | (z < -1.0e-10)).any(1).sum(),
        excess=np.maximum(0.0, z - p[:, :-1]).max(),
    )
    for k, v in checks.items():
        row[k + "_drift"] = (v - e).max()
        row[k + "_exact"] = v[eq].max(initial=0.0)
        if row[k + "_drift"] > 1e-10:
            raise ArithmeticError(row)
    if name == "tier-two" and not eq.all():
        raise ArithmeticError("All two-level rows must be exact")
    goods = []
    for tol in SCALES:
        t = clock()
        est, d = table.estimate(p)
        skip = d <= tol
        small = p[:, :-1].max(1) <= tol
        est[small & ~skip] = 0.0
        need = ~(skip | small)
        if need.any():
            est[need] = crossing(p[need], *obs)
        # A nearby prior has a different coordinate bound. Project the
        # approximate integral back to each original candidate's feasible range.
        est = np.clip(est, 0.0, p[:, :-1])
        seconds = clock() - t
        verify(p, est, tol, y)
        goods.append(
            dict(
                name=name,
                tol=tol,
                n=len(p),
                table=skip.sum(),
                small=(small & ~skip).sum(),
                exact=need.sum(),
                seconds=seconds,
                mae=abs(est - y).mean(),
                maximum=abs(est - y).max(),
                total=abs((est - y).sum(1)).max(),
            )
        )
    return row, goods


def decision(name, p, y, table, art, obs, stage, policy, x, grade):
    price = stage.fee
    truth, order = purchase(stage, x, policy, y)
    records = []
    for mode in ("full", "project", "network", "prior"):
        start = clock()
        if mode in ("full", "prior"):
            w = crossing(p, *obs) if mode == "full" else p[:, :-1]
            paid = choose(np.maximum(0.0, w), price, np.zeros_like(price, bool), 0.5, 0.5)
            opened = np.full(len(p), mode == "full", bool)
            initial = paid
            remarks = dict(
                queues=len(invoice(price, 0.5)), max_rounds=0, rounds=0, independent=0, exposed=0
            )
        else:
            paid, opened, initial, remarks = certificate(mode, p, price, table, art, obs)
        elapsed = clock() - start
        result = stage.order(np.where(paid, x.full, np.nan), paid, policy.law, policy.readout)
        delta = (paid != truth).any(1)
        if mode != "prior" and (delta.any() or (order != result).any()):
            raise ArithmeticError("A certified set changed")
        score = grade.evaluate(result[:, None, :])[:, 0, 0].mean()
        records.append(
            dict(
                name=name,
                method=mode,
                n=len(p),
                **remarks,
                seconds=elapsed,
                changed=delta.sum(),
                initial=(initial != truth).any(1).sum(),
                refined=opened.sum(),
                ndcg10=score,
                tokens=(paid * price).sum(),
                calls=paid.sum(),
                winners=(order[:, 0] != result[:, 0]).sum(),
                order=(order != result).any(1).sum(),
            )
        )
    return records


def measure(phase):
    net, roles = load()
    policy = roles["gradient"]
    assert policy.waves == 1 and policy.power == 0.5
    obs = net.off[0], net.on[0]
    table = TierField.load(OUT / "integral.npz")
    curve = TierField.load(OUT / "curve.npz")
    art = Artist.load("field", DEST / "field.npz")
    rate = json.loads((DEST / "methods.json").read_text())["mean_rate"]
    for source in (curve, table):
        for a, b in zip(obs, (source.negative, source.positive), strict=True):
            np.testing.assert_array_equal(a, b)
    names = (*TEST, "ordinary", "adverse", "fresh", "difficult", *["tier-" + s for s in PROBES])
    if phase == "pilot":
        names = ("tier-two", TEST[-1])
    rows = []
    proofs = []
    timed = []
    bounds = []
    cases = []
    prefix = "tier_" + phase
    for j, name in enumerate(names):
        start = clock()
        p, y, probe = inputs(name)
        real = name in TEST
        if real:
            x = Input.read(name)
            g = Grade.read(x, release_test=True)
            stage = net.stage(x.ids, x.positions, x.bcost)
            np.testing.assert_allclose(stage.p, p, rtol=0.0, atol=1.0e-13)
            truth, order = purchase(stage, x, policy, y)
        calls = {}
        for rep in range(3):
            offset = (j + rep) % len(TRIALS)
            todo = TRIALS[offset:] + TRIALS[:offset]
            if (j + rep) % 2:
                todo = todo[::-1]
            for k in todo:
                t = clock()
                w, used, exact = routed(k, p, table, art, obs, rate)
                sec = clock() - t
                timed.append(dict(name=name, method=k, n=len(p), rep=rep, seconds=sec))
                if rep:
                    np.testing.assert_array_equal(w, calls[k][0])
                else:
                    calls[k] = (w, used, exact)
        for k in TRIALS:
            w, used, exact = calls[k]
            d = abs(w - y)
            drift = abs(w.sum(-1) - y.sum(-1))
            z = dict(
                name=name,
                method=k,
                n=len(p),
                table=used.sum(),
                exact=exact.sum(),
                mae=d.mean(),
                maximum=d.max(),
                eff_mae=drift.mean(),
                eff_max=drift.max(),
                top=(w.argmax(1) != y.argmax(1)).sum(),
            )
            if real:
                paid, o = purchase(stage, x, policy, w)
                z.update(
                    changes=(paid != truth).any(1).sum(),
                    winners=(order[:, 0] != o[:, 0]).sum(),
                    ndcg10=g.evaluate(o[:, None, :])[:, 0, 0].mean(),
                    calls=paid.sum(),
                    tokens=(paid * stage.fee).sum(),
                )
            else:
                z.update(dict.fromkeys(["changes", "winners", "ndcg10", "calls", "tokens"], np.nan))
            rows.append(z)
        record, curves = enclosures(name, p, y, probe, curve, table, obs)
        proofs.append(record)
        bounds.extend(curves)
        if real:
            cases.extend(decision(name, p, y, table, art, obs, stage, policy, x, g))
        for label, lines in [
            ("cases", rows),
            ("timing", timed),
            ("proof", proofs),
            ("bounds", bounds),
            ("cert", cases),
        ]:
            if lines:
                write(prefix + "_" + label, lines)
        print(
            name, len(p), round(clock() - start, 2), record["ties"], record["hazards"], flush=True
        )
    if phase == "test":
        aggregate()


def aggregate():
    def get(label):
        return pd.read_csv(RESULTS / f"tier_test_{label}.csv")

    d = get("cases")
    times = get("timing").groupby(["name", "method"]).seconds.median()
    x = d.join(times, on=["name", "method"])
    x["panel"] = np.where(x.name.isin(TEST), "forums", x.name)
    results = []
    for (panel, method), w in x.groupby(["panel", "method"]):
        z = dict(panel=panel, method=method)
        for k in ("n", "table", "exact", "seconds", "top", "changes", "winners", "calls", "tokens"):
            z[k] = w[k].sum(min_count=1)
        for k in ("maximum", "eff_max"):
            z[k] = w[k].max()
        for k in ("mae", "eff_mae"):
            z[k] = np.average(w[k], weights=w.n)
        z["ndcg10"] = w.ndcg10.mean()
        results.append(z)
    write("tier_summary", results)
    cert = get("cert")
    out = cert.drop(columns=["name", "max_rounds", "ndcg10"]).groupby("method").sum()
    out["ndcg10"] = cert.groupby("method").ndcg10.mean()
    out["max_rounds"] = cert.groupby("method").max_rounds.max()
    out.reset_index().to_csv(RESULTS / "tier_cert.csv", index=False)
    grid = get("bounds").copy()
    grid["panel"] = np.where(grid.name.isin(TEST), "forums", grid.name)
    rows = []
    for (name, tol), v in grid.groupby(["panel", "tol"]):
        z = dict(
            panel=name,
            tol=tol,
            mae=np.average(v.mae, weights=v.n),
            maximum=v.maximum.max(),
            total=v.total.max(),
        )
        for k in ("n", "table", "small", "exact", "seconds"):
            z[k] = v[k].sum()
        rows.append(z)
    write("tier_grid", rows)


if __name__ == "__main__":
    if sys.argv[1] in ("pilot", "test"):
        measure(sys.argv[1])
    elif sys.argv[1] == "aggregate":
        aggregate()
    else:
        raise ValueError(sys.argv[1])

"""Compare every price change and hard display on the same document predictions."""

import json
import sys
import time
from collections import defaultdict

import numpy as np

from experiments.clause_calibrate import DEST, outfile
from experiments.clause_inference import write
from experiments.clause_views import comparison, details, stats, tables
from src.anchor_views import FILLS, POWERS, PRIMARY, conditional, fill, power, purchasable
from src.claim_anchor import solve
from src.claim_mask import Requirements, gap_best
from src.clause_data import read
from src.show_evidence import CAPS, render

LIMITS = CAPS["word"]


def check(old, new):
    x = np.r_[0, np.exp(old.log_price), np.exp(new.log_price)]

    def score(y):
        return (np.exp(y.log_mass)[:, None] - y.costs[:, None] * x).max(0)

    caps = np.unique(np.r_[old.costs, new.costs])
    by_cost = old.shown[np.searchsorted(old.costs, caps, "right") - 1]
    frozen = old.shown[np.searchsorted(old.costs, LIMITS, "right") - 1]
    rhs = new.display(caps)
    drift = score(new) - score(old)
    return dict(
        reference_knots=len(old.costs),
        change_points=len(caps),
        different=(by_cost != rhs).any(axis=1).sum(),
        unequal_bits=(by_cost != rhs).sum(),
        max_drift=np.abs(drift).max(),
        loss=max(0.0, -drift.min()),
        gain=max(0.0, drift.max()),
        level_misses=(frozen != new.display(LIMITS)).any(1).sum(),
    )


def process(a, margin, raw, direct, idx):
    ticks = {}
    views = {}
    releases = {}

    def timed(k, fn, *args):
        t = time.perf_counter()
        y = fn(*args)
        ticks[k] = time.perf_counter() - t
        return y

    if idx % 2 == 0:
        ref = timed("reference", a.prices)
    rates, w = timed("compile", solve, a)
    for gamma in POWERS:
        k = f"p{gamma:g}"
        h = timed(k + "_schedule", power, a, rates, gamma)
        views[k] = timed(k + "_display", h.display, LIMITS)
        releases[k] = len(h.costs)
        if gamma == 1:
            baseline = h
    for name in FILLS:
        views[name] = timed(name, fill, a, rates, margin, LIMITS, name)
    first = timed("first_only", gap_best, a.p, a.q, a.cost, LIMITS[:1])
    optimal = timed("fresh", gap_best, a.p, a.q, a.cost, LIMITS)
    assert abs(first.log_mass[0] - optimal.log_mass[0]) < 1e-8
    for name in dict.fromkeys(["chain_reverse", "chain", direct]):
        views[name] = timed(name, render, name, a.p, a.q, margin, raw, a.cost, LIMITS)
    views["fresh"] = optimal.shown
    if idx % 2:
        ref = timed("reference", a.prices)
    info = check(ref, baseline)
    board, integer, fractional = timed("certificate", purchasable, a, rates, LIMITS)
    assert np.array_equal(board, views["sum_single"])
    if max(np.max(optimal.log_mass - integer), np.max(integer - fractional)) > 1e-9:
        raise ArithmeticError("Log certificate inconsistent")
    for choice, mask in views.items():
        if np.any(mask @ a.cost > LIMITS):
            raise ArithmeticError("Unpaid words")
        if choice != "fresh" and not choice.endswith("_single") and np.any(mask[:-1] & ~mask[1:]):
            raise ArithmeticError("Unplanned withdrawal")
    all_scores = conditional(a, a.evidence(np.stack(list(views.values()))))
    ceiling = conditional(a, np.stack([optimal.log_mass, integer, fractional]))
    if np.max(all_scores - ceiling[0]) > 1e-8:
        raise ArithmeticError("Hard optimal value violated")
    return views, releases, ticks, info, w, all_scores, ceiling


def run(stage, model="shared", smoke=False):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    if stage == "test" and not (DEST / "grade.json").exists():
        raise ValueError("Lock decisions")
    if smoke and stage == "test":
        raise ValueError("Smoke on development")
    book = read(stage)
    selected = json.loads((DEST / f"{model}-views.json").read_bytes())["word"]["direct"]
    with np.load(outfile(model, stage)) as f:
        d = dict(f)
    stem = f"anchor_{model}_{stage}"
    if smoke:
        stem += "_smoke"
    prediction = defaultdict(lambda: np.zeros((3, *d["p"].shape), bool))
    ticks = defaultdict(float)
    execution = []
    utility = []
    bounds = []
    start = time.perf_counter()
    for i, r in enumerate(book.rows):
        for j in range(len(book.keys)):
            a = Requirements(d["p"][r, j], d["q"][r, j], book.words[r])
            y, k, t, z, w, s, b = process(
                a, d["prob"][r, j], d["raw"][r, j], selected, len(execution)
            )
            for name, m in y.items():
                prediction[name][:, r, j] = m
            for name, x in t.items():
                ticks[name] += x
            execution.append(
                dict(
                    doc=i,
                    topic=j,
                    spans=a.n,
                    words=a.total,
                    calls=w.calls,
                    visits=w.visits,
                    depth=w.depth,
                    **z,
                    **{f"size_{name}": u for name, u in k.items()},
                    **{f"seconds_{name}": v for name, v in t.items()},
                )
            )
            utility.append(s)
            bounds.append(b)
        if i % 10 == 0 or i + 1 == len(book):
            print(
                model,
                stage,
                i,
                len(book),
                round(time.perf_counter() - start, 2),
                round(ticks["reference"], 2),
                round(ticks["compile"], 3),
                flush=True,
            )
        if smoke and i >= 2:
            break
    write(stem + "_work", execution)
    write(stem + "_seconds", [dict(stage=stage, model=model, checks=len(execution), **ticks)])
    print(
        "max",
        max(v["max_drift"] for v in execution),
        "different",
        sum(v["different"] for v in execution),
        flush=True,
    )
    if smoke:
        return
    truth = book.marks(release=stage == "test")
    info = stats(book, truth)
    rows = []
    certificates = []
    panels = {}
    for j, (name, mask) in enumerate(prediction.items()):
        spent = ticks.get(name, 0.0)
        if name in FILLS:
            spent += ticks["compile"]
        elif name + "_schedule" in ticks:
            spent = ticks["compile"] + ticks[name + "_schedule"] + ticks[name + "_display"]
        x = details(book, truth, d, info, mask, "word", model not in ("external", "lexical"))
        panels[name] = x
        x["empty"] = x["count"] == 0
        if name.startswith("p") and f"size_{name}" in execution[0]:
            sizes = np.array([v[f"size_{name}"] for v in execution]).reshape(*info["pos"].shape)
            x["knots"] = np.broadcast_to(sizes, x["words"].shape)
        else:
            x["knots"] = np.full(x["words"].shape, np.nan)
        rows.extend(tables(model, name, "word", info, x, spent))
        for g, active in [("all", np.ones_like(info["pos"])), ("mentioned", info["pos"])]:
            use = active.reshape(-1)
            u = np.asarray(utility)[use, j, :]
            ref, whole, frac = np.moveaxis(np.asarray(bounds)[use], 1, 0)
            for i, cap in enumerate((*LIMITS, "all")):
                k = slice(None) if cap == "all" else i

                def offset(y, k=k, u=u):
                    return y[:, k] - u[:, k]

                row = dict(rule=name, group=g, level=cap, n=u[:, k].size)
                for key, diff in [
                    ("true", offset(ref)),
                    ("integer", offset(whole)),
                    ("fraction", offset(frac)),
                ]:
                    row.update(
                        {
                            key: diff.mean(),
                            key + "_max": diff.max(),
                            key + "_close": int((diff <= 0.001).sum()),
                        }
                    )
                certificates.append(row)
    write(stem, rows)
    write(stem + "_certificates", certificates)
    idx = np.random.default_rng(83).multinomial(
        len(book), np.full(len(book), 1 / len(book)), size=5000
    )
    refs = {k: panels[k] for k in ("chain_reverse", selected, "chain", "p0", "p1", "fresh")}
    diffs = comparison(model, PRIMARY, "word", info, panels[PRIMARY], refs, idx)
    write(stem + "_diff", diffs)


if __name__ == "__main__":
    run(*sys.argv[1:3], smoke="smoke" in sys.argv[3:])

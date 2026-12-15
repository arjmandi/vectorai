"""Reallocate context and price exact on-demand reranking. Train only on dev papers."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.allocate import utility
from src.data import OUT
from src.envelope import choose, extrema, raw, verify

from .allocation import evaluate, inputs
from .common import bootstrap, write
from .evidence_study import panel


def data(split):
    p = panel(split)
    x = inputs(p, split)
    # Strictly cheap features: position, length, query cues and cheap retrieval scores.
    # No rank, mean, dispersion or maximum over the expensive scores is allowed.
    x = x[:, :, :24].copy()
    z = p["cross"].astype("f")
    return p, x, z


def train(p, x, z, kind, mask):
    use = p["ok"] & mask[:, None]
    extra = {}
    d = x[use]
    if kind != "cheap":
        d = np.column_stack([d, z[use]])
        if kind == "monotone":
            extra["monotone_constraints"] = {d.shape[1] - 1: 1}
    model = CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.11,
        random_seed=6310,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
        **extra,
    )
    model.fit(d, p["truth"][use].astype(int))
    return model


def price(p, x, z, model, cheap, kind):
    ok = p["ok"]
    cheap_logits = np.zeros(ok.shape)
    cheap_logits[ok] = raw(cheap, x[ok])
    v = cheap_logits.copy()
    top = cheap_logits.copy()
    lo = cheap_logits.copy()
    t0 = time.perf_counter()
    if kind == "cheap":
        return v, top, lo, cheap_logits, 0, 0.0
    if kind == "monotone":
        top[ok] = raw(model, np.column_stack([x[ok], np.full(ok.sum(), 1e30, "f")]))
        lo[ok] = raw(model, np.column_stack([x[ok], np.full(ok.sum(), -1e30, "f")]))
        count = 2
    else:
        a, b, count = extrema(model, x[ok])
        lo[ok] = a
        top[ok] = b
    elapsed = time.perf_counter() - t0
    v[ok] = raw(model, np.column_stack([x[ok], z[ok]]))
    if kind == "monotone":
        lower, upper, _ = extrema(model, x[ok])
        assert np.allclose(lo[ok], lower, rtol=0, atol=1e-8) and np.allclose(
            top[ok], upper, rtol=0, atol=1e-8
        )
    assert np.all(lo <= v + 1e-8) and np.all(v <= top + 1e-8)
    return v, top + 1e-8, lo - 1e-8, cheap_logits, count, elapsed


def sub(p, rows):
    return {k: v[rows] for k, v in p.items()}


def weights(p, v, h, coarse, temp, cap):
    ok = p["ok"]
    normalizer = utility(coarse, ok, temp).sum(axis=1, keepdims=True).clip(min=1e-12)
    cutoff = coarse + cap
    exact = utility(np.minimum(v, cutoff), ok, temp) / normalizer
    upper = utility(np.minimum(h, cutoff), ok, temp) / normalizer
    return exact, upper


def collect(p, v, h, cheap, temp, cap, mode, k):
    scores, upper = weights(p, v, h, cheap, temp, cap)
    rule = {"depth": k} if mode == "fixed" else {"total": int(np.minimum(p["size"], k).sum())}
    answer, order, n = choose(scores, p["size"], **rule)
    t0 = time.perf_counter()
    sol = verify(upper, p["size"], lambda r, c: scores[r, c], **rule)
    elapsed = time.perf_counter() - t0
    assert np.array_equal(sol.selected, answer)
    valid = np.arange(v.shape[1])[None, :] < n[:, None]
    assert np.array_equal(sol.order[valid], order[valid])
    evidence = evaluate(p, order, n)
    evidence["reads"] = sol.observed.sum(1)
    evidence["slots"] = n
    return evidence, sol, elapsed


def tune():
    p, x, z = data("dev")
    fold = np.unique(p["group"], return_inverse=True)[1] % 4
    use = fold != 0
    check = ~use
    valid = sub(p, check)
    cheap = train(p, x, z, "cheap", use)
    rows = []
    for kind in ["cheap", "monotone", "unrestricted"]:
        model = cheap if kind == "cheap" else train(p, x, z, kind, use)
        v, h, _, coarse, _, _ = price(valid, x[check], z[check], model, cheap, kind)
        for temp in [0.6, 0.75, 1, 1.3]:
            for cap in [100.0] if kind == "cheap" else [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 100.0]:
                values, _, _ = collect(valid, v, h, coarse, temp, cap, "batch", 3)
                measured = {name: float(a.mean()) for name, a in values.items()}
                if kind == "cheap":
                    measured["reads"] = 0.0
                obj = (
                    0.55 * measured["recall"] + 0.25 * measured["complete"] + 0.20 * measured["hit"]
                )
                rows.append(dict(kind=kind, temp=temp, cap=cap, objective=obj, **measured))
    write("envelope_dev", rows)
    settings = {}
    for kind in ["cheap", "monotone", "unrestricted"]:
        for limit in [1000] if kind == "cheap" else [5, 8, 1000]:
            pool = [r for r in rows if r["kind"] == kind and r["reads"] <= limit]
            if not pool:
                continue
            val = max(pool, key=lambda r: r["objective"])
            settings[kind + str(limit)] = {k: val[k] for k in ("kind", "temp", "cap")}
            print(kind, limit, val, flush=True)
        if kind != "cheap":
            settings[kind + "_all"] = dict(kind=kind, temp=0.75, cap=100.0)
        train(p, x, z, kind, np.ones_like(use)).save_model(str(OUT / f"envelope-{kind}.cbm"))
    (OUT / "envelope.json").write_text(json.dumps(settings, indent=2) + "\n")


def test():
    p, x, z = data("test")
    mask = p["truth"].sum(1) > 1
    settings = json.loads((OUT / "envelope.json").read_text())
    nets = {
        k: CatBoostClassifier().load_model(str(OUT / f"envelope-{k}.cbm"))
        for k in ["cheap", "monotone", "unrestricted"]
    }
    results = {}
    trials = []
    detail = []
    bounds = []
    for kind, net in nets.items():
        v, h, lo, coarse, cells, sec = price(p, x, z, net, nets["cheap"], kind)
        bounds.append(
            dict(
                model=kind,
                valid=p["ok"].sum(),
                evaluated_levels=cells,
                elapsed=sec,
                mean_width=(h - lo)[p["ok"]].mean(),
            )
        )
        for name, cfg in settings.items():
            if cfg["kind"] != kind:
                continue
            for mode in ["fixed", "batch"]:
                last = None
                for k in [1, 3, 6, 12]:
                    values, sol, elapsed = collect(
                        p, v, h, coarse, cfg["temp"], cfg["cap"], mode, k
                    )
                    if last is not None:
                        assert np.all(~last | sol.selected)
                    last = sol.selected
                    if kind == "cheap":
                        values["reads"][:] = 0
                    results[name, mode, k] = values
                    for label, m in [("all", np.ones_like(mask)), ("multi", mask)]:
                        costs = values["reads"][m]
                        row = dict(
                            method=name,
                            mode=mode,
                            k=k,
                            group=label,
                            n=m.sum(),
                            temp=cfg["temp"],
                            cap=cfg["cap"],
                            full_reads=p["size"][m].mean(),
                            p95=np.quantile(costs, 0.95),
                            rounds=len(sol.rounds) if kind != "cheap" else 0,
                            planning_s=elapsed if label == "all" else "",
                            mismatches=0,
                            **{u: t[m].mean() for u, t in values.items()},
                        )
                        trials.append(row)
                        if label == "all" and k == 3 and mode == "batch":
                            print(
                                name,
                                *[
                                    round(row[t], 4)
                                    for t in ["reads", "hit", "recall", "complete", "rounds"]
                                ],
                                flush=True,
                            )
                    if mode == "batch" and k == 3:
                        for i, qid in enumerate(p["id"]):
                            detail.append(
                                dict(
                                    method=name,
                                    article=p["group"][i],
                                    id=qid,
                                    **{k: a[i] for k, a in values.items()},
                                )
                            )
    write("envelope", trials)
    write("envelope_details", detail)
    write("envelope_bounds", bounds)
    ci = []
    for (name, mode, k), values in results.items():
        if mode != "batch" or k != 3:
            continue
        for other, m in [("cheap1000", "batch"), (name, "fixed"), ("unrestricted_all", "batch")]:
            for metric in ["hit", "recall", "complete"]:
                a, lower_ci, u = bootstrap(
                    values[metric] - results[other, m, k][metric], p["group"]
                )
                ci.append(
                    dict(
                        policy=name,
                        control=other,
                        mode=m,
                        metric=metric,
                        delta=a,
                        lo=lower_ci,
                        hi=u,
                    )
                )
    write("envelope_paired", ci)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "tune":
            tune()
        elif s == "test":
            test()
        else:
            raise ValueError(s)

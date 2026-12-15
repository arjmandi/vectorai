"""New label-free priors for the 64 peaks and the decision about spending more windows."""

import json
import sys
import time
from itertools import product

import numpy as np
from catboost import CatBoostClassifier

from src.claims import distribution
from src.coverage import choose
from src.data import OUT, RESULTS
from src.effort import allocate, assign, distance

from .claim_fit import Batch
from .common import bootstrap, write
from .extend import COUNTS, best_mixture, display, posterior


def fit():
    p = Batch("cal")
    z, offset, count = p.estimate()
    ok, label = p.labels()
    hit = ok.any(1)
    records = []
    # Fit the conditional offset/anchor shape on located examples only.
    for temp, lt, bias in product(
        [0.65, 0.85, 1.0, 1.15, 1.35], [0.75, 1.0, 1.35], [-0.5, 0.0, 0.5]
    ):
        params = dict(temp=temp, length_temp=lt, bias=bias)
        v = distribution(z, offset, count, normal="raw", **params)
        prior = v.sum((1, 2))
        likelihood = (np.take_along_axis(v, label[:, :, None], axis=2)[:, :, 0] * ok).sum(1) / prior
        records.append(
            dict(
                **params,
                nll=-np.log(likelihood[hit].clip(min=1.0e-14)).mean(),
                brier=np.mean((np.minimum(1.0, prior) - hit) ** 2),
            )
        )
    best = min(records, key=lambda q: q["nll"])
    cfg = {k: best[k] for k in ("temp", "length_temp", "bias")}
    write("claims_choice", records)
    print("choice", cfg, round(best["nll"], 3), flush=True)
    (OUT / "claims.json").write_text(json.dumps(cfg, indent=2) + "\n")
    v = distribution(z, offset, count, normal="raw", **cfg)
    total = v.sum((1, 2))
    probs = v / total[:, None, None]
    x = presence_features(p, z, probs, total)
    model = CatBoostClassifier(
        iterations=100,
        depth=5,
        learning_rate=0.07,
        loss_function="Logloss",
        random_seed=6215,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, hit.astype(int))
    model.save_model(str(OUT / "claims-presence.cbm"))
    # Train a separate direct value forecaster. It never uses the in-sample presence estimate.
    ids, y, _ = choose(p.x, p.hi, probs, COUNTS, "bounded", start=p.lo)
    feat = expected_features(x, y)
    target = actual(ids, p)
    net = CatBoostClassifier(
        iterations=230,
        depth=5,
        learning_rate=0.065,
        loss_function="Logloss",
        random_seed=35623,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    net.fit(feat.reshape(-1, feat.shape[2]), target.ravel())
    net.save_model(str(OUT / "claims-value.cbm"))


def presence_features(p, z, v, prior):
    value = v.sum(2)
    s = p.data["field"][:, :, 0]
    return np.column_stack(
        [
            np.sort(z, axis=1)[:, -8:],
            np.sort(value, axis=1)[:, -8:],
            prior,
            (v * v).sum((1, 2)),
            (v * np.log(v + 1.0e-14)).sum((1, 2)),
            s[:, [0, 1, 2, 3, 7, 15, 31, 63]],
            s.mean(1),
            s.std(1),
            p.data["query"],
            p.data["work"][:, :3],
        ]
    )


def expected_features(base, y):
    increments = np.diff(y, axis=1, prepend=0.0)
    return np.concatenate(
        [
            np.broadcast_to(base[:, None, :], (*y.shape, base.shape[1])),
            y[:, :, None],
            increments[:, :, None],
            np.broadcast_to(np.arange(y.shape[1]), y.shape)[:, :, None],
        ],
        axis=2,
    )


def actual(ids, p):
    return (
        (
            (ids >= 2)
            & (ids - 2 <= p.start[:, None, None])
            & (ids + 3 >= p.start[:, None, None] + p.size[:, None, None])
        ).any(2)
    ).astype(int)


def forecast(p):
    cfg = json.loads((OUT / "claims.json").read_text())
    z, offset, count = p.estimate()
    v = distribution(z, offset, count, normal="raw", **cfg)
    total = v.sum((1, 2))
    probs = v / total[:, None, None]
    x = presence_features(p, z, probs, total)
    model = CatBoostClassifier().load_model(str(OUT / "claims-presence.cbm"))
    prob = model.predict_proba(x, thread_count=3)[:, 1]
    return probs, x, total, prob, cfg


def evaluate(name):
    p = Batch(name)
    z, offset, count = p.estimate()
    words = p.data["meta"][:, 0].astype(int).clip(1)
    n = len(p.x)
    root = "claims_" + name
    probs, x, total, prob, cfg = forecast(p)
    net = CatBoostClassifier().load_model(str(OUT / "claims-value.cbm"))
    truth = p.labels()[0].any(1)
    presence = []
    for tag, weight in [
        ("unit", np.ones(n)),
        ("frequency", np.full(n, 0.55)),
        ("clipped", np.minimum(total, 1.0)),
        ("fit", prob),
    ]:
        presence.append(
            dict(
                method=tag,
                average=weight.mean(),
                true=truth.mean(),
                brier=np.mean((truth - weight) ** 2),
            )
        )
    write(root + "_presence", presence)
    outputs = {}
    forecasts = {}
    times = []
    plans = {}
    kinds = ("greedy", "individual", "spaced", "bounded")
    for mode in kinds:
        t0 = time.perf_counter()
        ans, y, w = choose(p.x, p.hi, probs, COUNTS, mode, start=p.lo)
        times.append(dict(method=mode, seconds=time.perf_counter() - t0))
        plans[mode] = ans
        forecasts[mode] = y
    other = {
        "plain": posterior(p.data["field"][:, :, 0]),
        "undivided": distribution(z, offset, count, divide=0.0, normal="unit", **cfg),
        "default": distribution(z, offset, count, normal="unit"),
    }
    for tag, v in other.items():
        t0 = time.perf_counter()
        ids, y, w = choose(p.x, p.hi, v, COUNTS, "bounded", start=p.lo)
        times.append(dict(method=tag, seconds=time.perf_counter() - t0))
        plans[tag] = ids
        forecasts[tag] = y
    for gap in (1, 2, 3, 4, 5):
        seq, _ = distance(p.x, max(COUNTS), gap)
        plans["distance" + str(gap)] = np.broadcast_to(
            seq[:, None, :], (n, len(COUNTS), len(COUNTS))
        )
    score = forecasts["bounded"]
    aug = expected_features(x, score)
    direct = net.predict_proba(aug.reshape(-1, aug.shape[-1]), thread_count=3)[:, 1].reshape(
        score.shape
    )
    direct = np.maximum.accumulate(direct, axis=1)
    methods = []
    counts = {}

    def add(tag, ids, k, regret=0.0):
        display_cost = display(ids, k, words, p.start, p.size)
        outputs[tag] = display_cost
        methods.append(
            dict(method=tag, n=n, lp_gap=regret, **{u: t.mean() for u, t in display_cost.items()})
        )

    for op, ans in plans.items():
        for k in COUNTS:
            add(op + f"_{k}", ans[:, k - 1, :k], k)
    fixed = list(outputs)
    for k in [3, 5, 8, 12]:
        for op, weight in [
            ("unit", np.ones(n)),
            ("clip", np.minimum(1.0, total)),
            ("calibrated", prob),
            ("raw", total),
        ]:
            use = assign(score * weight[:, None], n * k)
            counts[op + f"_{k}"] = use
            add(op + f"_{k}", plans["bounded"][p.i, use - 1], use)
        for tag, z0, readout in [
            ("direct", direct, "bounded"),
            ("increment", forecasts["greedy"] * prob[:, None], "greedy"),
        ]:
            use, gap = allocate(z0, n * (k - 1))
            use += 1
            counts[tag + f"_{k}"] = use
            add(tag + f"_{k}", plans[readout][p.i, use - 1], use, gap / n)
    diff = []
    for tag in [
        *counts,
        "bounded_8",
        "greedy_8",
        "bounded_1",
        "bounded_3",
        "bounded_5",
        "bounded_12",
    ]:
        k = tag.split("_")[1]
        for base in [
            "plain",
            "greedy",
            "individual",
            "spaced",
            "bounded",
            "undivided",
            "default",
            "unit",
            "calibrated",
            "direct",
        ]:
            ref = base + "_" + k
            if ref == tag or ref not in outputs:
                continue
            for metric in ("full", "union", "recall", "unique", "new_words"):
                change = outputs[tag][metric] - outputs[ref][metric]
                delta, lo, hi = bootstrap(change, p.groups)
                diff.append(
                    dict(
                        method=tag,
                        baseline=ref,
                        metric=metric,
                        delta=delta,
                        lo=lo,
                        hi=hi,
                        wins=(change > 0).sum(),
                        losses=(change < 0).sum(),
                    )
                )
    hull = []
    for tag in [
        "bounded_8",
        "calibrated_8",
        "unit_8",
        "direct_8",
        "increment_8",
        "calibrated_3",
        "calibrated_5",
        "calibrated_12",
    ]:
        for target in ("full", "union"):
            for cost in ("windows", "words", "unique", "new_words"):
                limit = outputs[tag][cost].mean()
                best, a, b, t = best_mixture({k: outputs[k] for k in fixed}, limit, cost, target)
                change = (
                    outputs[tag][target] - t * outputs[a][target] - (1 - t) * outputs[b][target]
                )
                d, lo, hi = bootstrap(change, p.groups)
                hull.append(
                    dict(
                        method=tag,
                        cost=cost,
                        metric=target,
                        limit=limit,
                        a=a,
                        b=b,
                        weight=t,
                        oracle=best,
                        delta=d,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(root, methods)
    write(root + "_diff", diff)
    write(root + "_hull", hull)
    write(root + "_solver", times)
    np.savez_compressed(
        RESULTS / (root + ".npz"),
        **{k: v for k, v in plans.items() if k in ["bounded", "greedy", "individual", "plain"]},
        **counts,
        present=prob,
        direct=direct,
    )
    for r in methods:
        if r["method"].endswith("_8"):
            print(
                name,
                r["method"],
                round(r["full"], 4),
                round(r["union"], 4),
                round(r["unique"], 2),
                round(r["new_words"], 1),
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job in {"hold", "trial"}:
            evaluate(job)
        else:
            raise ValueError(job)

"""Which parts of a full reranker does the reader need? Learn from deliberately missing logits."""

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.allocate import utility
from src.data import OUT
from src.envelope import choose, raw

from .allocation import evaluate
from .common import bootstrap, write
from .envelope_eval import data, train


def predict(model, x, ok):
    y = np.full(ok.shape, -1e6)
    y[ok] = raw(model, x[ok])
    return y


def cross_features(x, z, ok):
    """Use only the supplied vector. Training and evaluation share this exact transformation."""
    n = ok.sum(1, keepdims=True)
    mean = (z * ok).sum(1, keepdims=True) / n
    sd = np.sqrt((((z - mean) ** 2) * ok).sum(1, keepdims=True) / n)
    arr = [x]
    for a in [z, (z - mean) / sd.clip(min=1e-6)]:
        s = np.where(ok, a, -1e6)
        order = np.argsort(-s, axis=1, kind="stable")
        r = np.argsort(order, axis=1)
        best = np.take_along_axis(s, order[:, :1], axis=1)
        gap = best - np.take_along_axis(s, order[:, 1:2], axis=1)
        arr.append(np.stack([a, r, a - best, np.broadcast_to(gap, ok.shape)], axis=-1))
    return np.concatenate(arr, axis=-1).astype("f")


def observed(p, prior, k, adaptive=False):
    sizes = p["size"]
    if adaptive:
        _, _, n = choose(utility(prior, p["ok"], 0.6, 1.0), sizes, total=np.minimum(k, sizes).sum())
        # Retain this query's first n ordered passages. No source labels inform n.
    else:
        n = np.minimum(sizes, k)
    rank = np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1)
    return (rank < n[:, None]) & p["ok"]


def partial(x, z, pred, ok, seen):
    vals = pred.copy()
    vals[seen] = z[seen]
    # The expensive scores not in seen have never been requested by the online rule.
    features = cross_features(x, vals, ok)
    features = np.concatenate([features, seen[:, :, None].astype("f")], axis=-1)
    return features


def regressor(p, x, z, rows):
    valid = p["ok"] & rows[:, None]
    model = CatBoostRegressor(
        iterations=160,
        depth=5,
        learning_rate=0.13,
        random_seed=201,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x[valid], z[valid])
    return model


def fit():
    p, x, z = data("dev")
    fold = np.unique(p["group"], return_inverse=True)[1] % 4
    cheap = np.full(z.shape, -1e6)
    pred = np.zeros_like(z)
    for k in range(4):
        rows = fold != k
        model = train(p, x, z, "cheap", rows)
        mask = p["ok"] & ~rows[:, None]
        cheap[mask] = raw(model, x[mask])
        approx = regressor(p, x, z, rows)
        pred[mask] = approx.predict(x[mask], thread_count=1)
    regressor(p, x, z, np.ones_like(fold, bool)).save_model(str(OUT / "impute.cbm"))
    samples = []
    for k in [1, 3, 6, 12]:
        for adaptive in [True, False]:
            seen = observed(p, cheap, k, adaptive)
            h = partial(x, z, pred, p["ok"], seen)
            samples.append(h[p["ok"]])
    target = p["truth"][p["ok"]]
    model = CatBoostClassifier(
        iterations=200,
        depth=5,
        learning_rate=0.115,
        random_seed=572,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(np.concatenate(samples), np.tile(target, len(samples)).astype(int))
    model.save_model(str(OUT / "partial.cbm"))


def assess():
    p, x, z = data("test")
    ok = p["ok"]
    cheap = predict(CatBoostClassifier().load_model(str(OUT / "envelope-cheap.cbm")), x, ok)
    w = CatBoostRegressor().load_model(str(OUT / "impute.cbm"))
    pred = np.zeros_like(z)
    pred[ok] = w.predict(x[ok], thread_count=1)
    clf = CatBoostClassifier().load_model(str(OUT / "partial.cbm"))
    full = CatBoostClassifier().load_model(str(OUT / "allocation.cbm"))
    scores = {}
    scores["cheap"] = (cheap, np.zeros_like(ok))
    scores["full"] = (predict(full, cross_features(x, z, ok), ok), ok)
    for k in [1, 2, 3, 4, 6, 8, 12, 16, 24]:
        for route in ["fixed", "adaptive"]:
            seen = observed(p, cheap, k, route == "adaptive")
            features = partial(x, z, pred, ok, seen)
            for name, m, ref in [("trained", clf, features), ("fill", full, features[:, :, :-1])]:
                scores[f"{name}_{route}{k}"] = (predict(m, ref, ok), seen)
    rows = []
    ci = []
    stats = {}
    for name, (logits, seen) in scores.items():
        for mode in ["fixed", "batch"]:
            weights = utility(logits, ok, 0.75, 1.0)
            args = dict(total=3 * len(ok)) if mode == "batch" else dict(depth=3)
            chosen, rank, size = choose(weights, p["size"], **args)
            v = evaluate(p, rank, size)
            stats[name, mode] = v
            rows.append(
                dict(
                    method=name,
                    display=mode,
                    reads=seen.sum(1).mean(),
                    p95=np.quantile(seen.sum(1), 0.95),
                    unverified=(chosen & ~seen).sum() / chosen.sum(),
                    **{k: d.mean() for k, d in v.items()},
                )
            )
            for control in ["cheap", "full"]:
                if (control, mode) not in stats:
                    continue
                for metric in ["hit", "recall", "complete"]:
                    a, lower_ci, u = bootstrap(
                        v[metric] - stats[control, mode][metric], p["group"], n=2500
                    )
                    ci.append(
                        dict(
                            method=name,
                            display=mode,
                            control=control,
                            metric=metric,
                            delta=a,
                            lo=lower_ci,
                            hi=u,
                        )
                    )
    write("partial", rows)
    write("partial_paired", ci)
    for r in rows:
        if r["display"] == "batch" and "fill" not in r["method"]:
            print(
                r["method"],
                *[round(r[k], 4) for k in ["reads", "hit", "recall", "complete", "unverified"]],
                flush=True,
            )


if __name__ == "__main__":
    fit()
    assess()

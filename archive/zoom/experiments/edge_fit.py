"""Use development labels exclusively for calibration. Generate sealed, sparse plans."""

import hashlib
import json
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit

from src.data import RESULTS
from src.edge_data import DIR, VERSIONS, Article, digest, flatten, gold, items
from src.edge_decide import alternatives, choose, matches, on_price
from src.edge_features import FAMILIES, FLOOR, make
from src.edge_law import SCALE, Law, Panel, quantize, train_counts

from .common import write


def addresses(docs, records, ptr):
    parts = [
        np.asarray(flatten(doc, gold(q)), dtype=np.int64) + a * 96
        for a, doc, q in zip(ptr[:-1], docs, records, strict=True)
    ]
    return np.concatenate(parts)


def point(split):
    return DIR / f"{split}_all.star.npz"


def margins(split):
    with np.load(point(split)) as f:
        ptr, raw = f["ptr"], f["scores"]
    if raw.shape != (ptr[-1], 96) or not np.isfinite(raw).all():
        raise ValueError("Check margins")
    return ptr, raw


def machine():
    return CatBoostClassifier(
        loss_function="Logloss",
        depth=6,
        iterations=200,
        learning_rate=0.1,
        l2_leaf_reg=4,
        random_seed=41367,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def model_path(version, family):
    return DIR / f"model_{version}_{family}.cbm"


def prior_path(version):
    return DIR / f"prior_{version}.npz"


def design_key(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def fit(batch, y, version, family):
    names, data = batch.select(family)
    folds = batch.folds
    starts = perf_counter()
    prob = np.full(len(data), np.nan)
    recap = []
    for fold in (*range(5), "all"):
        valid = np.zeros(len(data), bool) if fold == "all" else folds == fold
        train = ~valid
        model = machine()
        a = perf_counter()
        model.fit(data if not valid.any() else data[train], y[train].astype(int))
        seconds = perf_counter() - a
        if fold == "all":
            path = model_path(version, family)
            model.save_model(path)
        else:
            prob[valid] = model.predict_proba(data[valid], thread_count=1)[:, 1]
        recap.append(
            dict(
                version=version,
                family=family,
                fold=fold,
                rows=int(train.sum()),
                positive=int(y[train].sum()),
                valid=int(valid.sum()),
                held=int(y[valid].sum()),
                seconds=seconds,
                columns=len(names),
                design=design_key(names),
                digest=digest(path) if fold == "all" else "",
            )
        )
        print(
            version, family, fold, int(valid.sum()), round(perf_counter() - starts, 2), flush=True
        )
    if not np.all(np.isfinite(prob)):
        raise ValueError("Missed rows")
    importance = [
        dict(version=version, family=family, feature=k, importance=v)
        for k, v in zip(names, model.get_feature_importance(thread_count=1), strict=True)
    ]
    info = dict(key=design_key(names), digest=digest(path))
    return quantize(prob), recap, importance, info


def infer(batch, version, family, info):
    names, data = batch.select(family)
    path = model_path(version, family)
    if design_key(names) != info["key"] or digest(path) != info["digest"]:
        raise ValueError("Features or model changed")
    model = machine()
    model.load_model(path)
    return quantize(model.predict_proba(data, thread_count=1)[:, 1])


def learn(version):
    train = items("train", version)
    total, freq = train_counts(train)
    del train
    law = Law(total, freq)
    np.savez(prior_path(version), total=total, freq=freq)
    data = items("dev", version)
    docs = [Article.from_record(q) for q in data]
    if version != "original" and docs != [Article.from_record(q) for q in items("dev")]:
        raise ValueError("A different set of documents")
    ptr, raw = margins("dev")
    truth = addresses(docs, data, ptr)
    start = perf_counter()
    batch = make(docs, ptr, raw, law)
    panel = Panel(law, batch.sizes, batch.index)
    y = matches(batch.index, truth)
    print(
        version,
        batch.design.shape,
        y.sum(),
        len(truth),
        round(perf_counter() - start, 2),
        flush=True,
    )
    seed = np.flatnonzero(raw > FLOOR)
    target = matches(seed, truth)
    values = raw.ravel()[seed].astype(np.float64)
    adjusted, _ = choose(values, target, len(truth), FLOOR, 1000.0)
    released = on_price(values, target, len(truth), -0.5)
    # Even perfect recovery of all labels cannot make a lower cutoff competitive.
    if len(truth) * (adjusted.n + len(truth)) >= adjusted.ok * (len(values) + len(truth)):
        raise ValueError("Check global optimum below the candidate floor")
    candidates = {"released": released, "adjusted": adjusted}
    prices = {k: {"chosen": v.price} for k, v in candidates.items()}
    models, table, training, features = {}, [], [], []
    for name, result in candidates.items():
        table.append(
            dict(
                version=version,
                method=name,
                view="chosen",
                **result.summary(),
                violations="",
                reachable=int(target.sum()),
            )
        )
    allq = {"sigmoid": quantize(expit(raw.ravel()[batch.index].astype("d")))}
    for family in FAMILIES:
        q, logs, weights, info = fit(batch, y, version, family)
        training.extend(logs)
        features.extend(weights)
        allq[family] = q
        models[family] = info
    for family, q in allq.items():
        sample = panel.fields(q)
        checks = {0, SCALE // 2, SCALE}
        for kind, rates in sample.items():
            name = family + "." + kind
            chosen, coarse = choose(rates, y, len(truth))
            review = on_price(rates, y, len(truth), chosen.price // 2)
            candidates[name] = chosen
            prices[name] = {}
            for view, result in (("short", coarse), ("chosen", chosen), ("review", review)):
                checks.add(result.price)
                prices[name][view] = result.price
                table.append(
                    dict(
                        version=version,
                        method=name,
                        view=view,
                        **result.summary(),
                        violations=panel.violations((rates > result.price).astype("i")),
                        reachable=int(y.sum()),
                    )
                )
            print(version, name, chosen.summary(), flush=True)
        panel.fields(q, checks)
    against = alternatives(candidates)
    print("contrasts", version, against, flush=True)
    plan = dict(
        version=version,
        prior=digest(prior_path(version)),
        margins=digest(point("dev")),
        models=models,
        against=against,
        prices=prices,
    )
    write(f"edge_{version}_dev", table)
    write(f"edge_{version}_training", training)
    write(f"edge_{version}_features", features)
    np.savez_compressed(RESULTS / f"edge_{version}_dev.npz", index=batch.index, **allq)
    path = RESULTS / f"edge_{version}_plan.json"
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


def frozen(version):
    plan = json.loads((RESULTS / f"edge_{version}_plan.json").read_text())
    path = prior_path(version)
    if version != plan["version"] or digest(path) != plan["prior"]:
        raise ValueError("New conventions would invalidate the evaluation")
    with np.load(path) as f:
        law = Law(f["total"], f["freq"])
    return plan, law


if __name__ == "__main__":
    for key in VERSIONS:
        learn(key)

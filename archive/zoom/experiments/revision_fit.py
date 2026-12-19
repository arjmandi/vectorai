"""Estimate the value of more evidence using only the training reserve."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import OUT
from src.edge_data import digest
from src.enumeration import DIR, canonical, intervals, records
from src.revision_area import GATES
from src.revision_inputs import ARMS, Design, entry, features
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source
from .referral_fit import inventory

FOLDER = DIR / "revision"
NETS = OUT / "revision"
STAGES = ("local", "full")
LABELS = ("empty", "name")


def prepare():
    check_source("MultiSpanQA_expand_data.zip")
    for seal in (
        "REVISION-PLAN",
        "REVISION-FIT",
        "ENUMERATION-FROZEN",
        *(f"ENUMERATION-{k.upper()}" for k in ARMS),
    ):
        verify(seal + ".sha256")


def examples(split):
    if split == "reserve":
        data = [r for r in records("train") if r.x.held]
        if len(data) != 1574:
            raise ValueError("Check reserve")
        return data
    if split == "valid":
        data = list(records("valid", labeled=False))
        if len(data) != 1959 or any(r.tags for r in data):
            raise ValueError("No validation references here")
        return data
    raise ValueError("Not a designated split")


def archived(data, split, arm):
    if arm not in ARMS or split not in ("valid", "reserve"):
        raise ValueError("Unknown reader or split")
    with np.load(DIR / f"{split}-{arm}-4.npz", allow_pickle=False) as t:
        if str(t["source"]) != digest(DIR / f"{arm}-4.safetensors") or str(
            t["inventory"]
        ) != inventory(data):
            raise ValueError("Check archived scores")
        ptr, raw = t["ptr"], t["scores"]
    if (
        ptr[0] != 0
        or not np.array_equal(np.diff(ptr), [len(r.x.words) for r in data])
        or raw.shape != (ptr[-1], 2 if arm == "ends" else 3)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Incomplete word predictions")
    return [raw[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def assemble(data, split, stage):
    if stage not in STAGES:
        raise ValueError("Unknown observation")
    arms = ARMS[:1] if stage == "local" else ARMS
    scores = [archived(data, split, k) for k in arms]
    rows = [entry(r.x, raw) for r, *raw in zip(data, *scores, strict=True)]
    return rows, Design.from_rows(rows)


def holdouts(data):
    # A fresh hash avoids degenerating when conditioned on the existing mod-ten reserve.
    return np.array(
        [
            int.from_bytes(sha256(("fold1/" + " ".join(r.x.words)).encode()).digest()[:8], "big")
            % 5
            for r in data
        ]
    )


def estimator(regression, gate):
    cls = CatBoostRegressor if regression else CatBoostClassifier
    return cls(
        iterations=100 if gate else 140,
        depth=4,
        learning_rate=0.05 if gate else 0.06,
        l2_leaf_reg=5 if gate else 3,
        random_seed=9263 if gate else 73117,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def fit_pair(design, labels, ids):
    results = []
    for x, y in zip(
        design.inputs(ids), (labels[0][ids], labels[1][ids[design.owner]]), strict=True
    ):
        if len(x) != len(y) or len(np.unique(y)) != 2:
            raise ValueError("Need both binary classes")
        model = estimator(False, False)
        model.fit(x, y)
        results.append(model)
    return results


def predict(models, design, ids):
    p = [
        m.predict_proba(x, thread_count=1)[:, 1] if len(x) else np.empty(0)
        for m, x in zip(models, design.inputs(ids), strict=True)
    ]
    return design.assign(*p, ids)


def save(model, name, n, records):
    path = NETS / f"{name}.cbm"
    model.save_model(str(path))
    records.append(
        dict(
            name=name,
            n=n,
            width=len(model.feature_names_),
            bytes=path.stat().st_size,
            sha256=digest(path),
        )
    )


def crossfit(design, gold, fold, stage, registry, splits):
    labels = design.labels(gold)
    out = {}
    for i in range(5):
        val = fold == i
        fit = ~val
        if not val.any() or not fit.any():
            raise ValueError("Empty partition")
        models = fit_pair(design, labels, fit)
        pred = predict(models, design, val)
        if out.keys() & pred.keys():
            raise ArithmeticError("Repeated prediction")
        out.update(pred)
        splits.append(
            dict(
                stage=stage,
                fold=i,
                train=fit.sum(),
                test=val.sum(),
                train_names=fit[design.owner].sum(),
                test_names=val[design.owner].sum(),
                empty=labels[0][val].sum(),
                hits=labels[1][val[design.owner]].sum(),
            )
        )
        print(stage, i, len(out), flush=True)
    full = fit_pair(design, labels, np.ones(len(fold), bool))
    for k, m, y in zip(LABELS, full, labels, strict=True):
        save(m, f"{stage}_{k}", len(y), registry)
    return [out[i] for i in range(len(fold))]


def main():
    prepare()
    data = examples("reserve")
    gold = [canonical(r.x, intervals(r.tags)) for r in data]
    fold = holdouts(data)
    registry, splits = [], []
    NETS.mkdir(exist_ok=True, parents=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    panels = []
    start = perf_counter()
    for stage in STAGES:
        rows, design = assemble(data, "reserve", stage)
        predictions = crossfit(design, gold, fold, stage, registry, splits)
        panels.append(predictions)
        if stage == "local":
            inputs = np.stack([features(r, m) for r, m in zip(rows, predictions, strict=True)])
    old, new = panels
    targets = np.stack([a.targets(b, y) for a, b, y in zip(old, new, gold, strict=True)])
    if not np.isfinite(targets).all() or targets[:, 0].min() < 0:
        raise ArithmeticError("Inconsistent target")
    diagnostics = []
    for j, key in enumerate(GATES):
        model = estimator(key != "change", True)
        y = targets[:, j]
        model.fit(inputs, y)
        save(model, "priority_" + key, len(y), registry)
        diagnostics.append(
            dict(
                name=key,
                n=len(y),
                mean=y.mean(),
                sd=y.std(),
                lo=y.min(),
                hi=y.max(),
                negative=(y < -1e-10).sum(),
                positive=(y > 1e-10).sum(),
                corr_signed=np.corrcoef(y, targets[:, 1])[0, 1],
            )
        )
    write("revision_fits", registry)
    write("revision_folds", splits)
    write("revision_targets", diagnostics)
    print("seconds", perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

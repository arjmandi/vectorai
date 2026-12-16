"""Fit five versions of the response forecaster and independent posterior models."""

import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.data import OUT
from src.edge_data import digest
from src.influence_features import draw
from src.race_review import Adjust, Linear, regress
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.scatter_fit import (
    FOLDS,
    KINDS,
    LEVEL,
    MODES,
    SEED,
    VARIANTS,
    bins,
    cheap,
    initial,
    reports,
)
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .race_merge import stack
from .role_panel import labels
from .scatter_panel import panels, table

DEST = OUT / "scatter"


def where(name, fold):
    if fold not in FOLDS or name not in VARIANTS:
        raise ValueError("Unknown estimator")
    suffix = ".cbm" if name in MODES else ".npz"
    return DEST / (name + suffix) if fold == -1 else HOME / f"scatter-{name}-{fold}{suffix}"


def examples(b, data, y, price, m):
    if b not in titles("val") or not (data["title"] == b).all():
        raise ValueError("Development only")
    s = data[PRIMARY]
    fixed = initial(s)
    x = cheap(data, price, fixed, y[fixed])
    use = m["unique"]
    hit = m["hits"][use] > 0
    a, j, weight = draw(s[use], hit, SEED + b)
    idx = np.flatnonzero(use)[a], j
    raw = y[idx]
    seen = fixed[idx]
    z = np.where(seen, raw, LEVEL[bins(raw)])
    post = (s[idx], hit[a, j], weight)
    return {
        "response": (x[~fixed], bins(y[~fixed])),
        "bins": (reports(x[idx], z), *post),
        "continuous": (reports(x[idx], raw), *post),
    }


def all_examples():
    from .role_panel import get

    base = get("val")
    meta = labels(base, "val")
    result = {}
    for b, data, y, price in panels("val"):
        m = base["title"] == b
        np.testing.assert_array_equal(base["ids"][m], data["ids"])
        grade = dict(unique=meta.unique[m], hits=meta.hits[m])
        result[b] = examples(b, data, y, price, grade)
    return result


def classifier(ordinal):
    return CatBoostClassifier(
        iterations=96 if ordinal else 156,
        depth=5 if ordinal else 6,
        learning_rate=0.12 if ordinal else 0.075,
        l2_leaf_reg=6.0 if ordinal else 8.0,
        border_count=64,
        random_seed=SEED,
        thread_count=3,
        loss_function="MultiClass" if ordinal else "Logloss",
        verbose=False,
        allow_writing_files=False,
    )


def restore(fold=-1):
    verify("SCATTER-MODELS.sha256", ("results/scatter_models.csv",))
    models = {}
    for r in table("models"):
        if int(r["fold"]) != fold:
            continue
        name = r["name"]
        dest = where(name, fold)
        if digest(dest) != r["sha256"] or name in models:
            raise ValueError("Changed parameters")
        if name in MODES:
            model = CatBoostClassifier().load_model(str(dest))
            if len(model.feature_names_) != int(r["width"]) or model.tree_count_ != int(r["trees"]):
                raise ValueError("Invalid tree model")
        else:
            model = Linear.load(dest)
            if len(model.mu) != int(r["width"]):
                raise ValueError("Invalid linear estimate")
        models[name] = model
    if set(models) != set(VARIANTS):
        raise ValueError("Missing model")
    return models["response"], {k: Adjust(models[k + "_ridge"], models[k]) for k in KINDS}


def fit(fold, kind, sample, log):
    chosen = [b for b in titles("val") if b % 4 != fold]
    if len(chosen) != (8 if fold == -1 else 6):
        raise ValueError("Fold composition")
    stackdata = stack([sample[b][kind] for b in chosen])
    ordinal = kind == "response"
    extra = {}
    if ordinal:
        x, y = stackdata
        bins_present = np.unique(y)
        np.testing.assert_array_equal(bins_present, np.arange(len(LEVEL)))
        weight = np.ones(len(y))
    else:
        x, s, y, weight = stackdata
        extra = dict(weight=weight, baseline=s)
    info = dict(
        fold=fold,
        books="-".join(map(str, chosen)),
        rows=len(x),
        width=x.shape[1],
        positive=0 if ordinal else int(y.sum()),
        classes=len(LEVEL) if ordinal else 2,
        mass=weight.sum(),
    )
    if not np.isfinite(x).all() or x.dtype != np.float32 or not np.all(weight > 0):
        raise ValueError("Invalid calibration rows")
    sample_rows = x[:: max(1, len(x) // 64)]
    if not ordinal:
        t = time.perf_counter()
        ridge = regress(x, s, y, weight)
        elapsed = time.perf_counter() - t
        dest = where(kind + "_ridge", fold)
        ridge.dump(dest)
        np.testing.assert_array_equal(
            Linear.load(dest).change(sample_rows), ridge.change(sample_rows)
        )
        log.append(
            dict(name=kind + "_ridge", **info, trees=0, seconds=elapsed, sha256=digest(dest))
        )
    t = time.perf_counter()
    model = classifier(ordinal)
    model.fit(Pool(x, label=y.astype("i"), thread_count=3, **extra))
    elapsed = time.perf_counter() - t
    dest = where(kind, fold)
    model.save_model(str(dest))
    after = CatBoostClassifier().load_model(str(dest))
    for mode in ("RawFormulaVal", "Probability"):
        x1 = model.predict(sample_rows, prediction_type=mode, thread_count=1)
        x2 = after.predict(sample_rows, prediction_type=mode, thread_count=1)
        np.testing.assert_array_equal(x1, x2)
    log.append(
        dict(name=kind, **info, trees=model.tree_count_, seconds=elapsed, sha256=digest(dest))
    )
    print("tree", kind, fold, len(x), round(elapsed, 2), flush=True)


def main():
    for item in ("SCATTER-FIT", "SCATTER-LEARN", "SCATTER-VAL"):
        verify(item + ".sha256")
    DEST.mkdir(exist_ok=True)
    state = all_examples()
    ledger = []
    for fold in FOLDS:
        for name in MODES:
            fit(fold, name, state, ledger)
    if len(ledger) != len(VARIANTS) * len(FOLDS):
        raise ArithmeticError("Repeated or incomplete fit")
    write("scatter_models", ledger)


if __name__ == "__main__":
    main()

"""Grouped cross-fitting. Only development targets can enter these model updates."""

import shutil
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from src.data import OUT
from src.edge_data import digest
from src.influence import VARIANTS
from src.influence_features import draw
from src.race_review import Adjust, Linear, features
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_panel import extract, matrix, read_panel, rows
from .influence_read import DEPTHS, obtain, paid
from .race_merge import fit, stack, weights
from .role_panel import get, labels

DEST = OUT / "influence"
TAG = "influence-observed"
FOLDS = (0, 1, 2, 3, -1)


def model_path(key, fold):
    if key not in (*VARIANTS, "paid", "ridge") or fold not in FOLDS:
        raise ValueError("Check calibration type")
    ext = ".npz" if key == "ridge" else ".cbm"
    if fold == -1:
        return DEST / (key + ext)
    if key in ("paid", "ridge"):
        return weights(TAG, fold)[int(key == "paid")]
    return HOME / f"update-{key}-{fold}.cbm"


def samples(data, obs, meta, b):
    if b not in titles("val"):
        raise ValueError("Fit only in development")
    want = data["title"] == b
    use = meta.unique[want]
    fac = np.flatnonzero(use)
    s = data[PRIMARY][want][use]
    cost = data["words"][want][use]
    hit = meta.hits[want][use] > 0
    v = extract(obs, want & meta.unique)
    a, c, w = draw(s, hit, 1681 + int(b))
    ix = fac[a], c
    ref = []
    entries = []
    with read_panel(b) as panel:
        for d in DEPTHS:
            z = paid(v, d)
            k = z["k"]
            source = np.take_along_axis(s, k, axis=1)
            y = np.take_along_axis(hit, k, axis=1)
            x = features(s, cost, k, z["z"])
            ref.append(
                (
                    x.reshape(-1, x.shape[-1]),
                    source.ravel(),
                    y.ravel(),
                    np.full(y.size, 96.0 / (len(DEPTHS) * d)),
                )
            )
            core = matrix(panel, d, "local", ix)
            extra = [panel[key + str(d)][ix] for key in VARIANTS[1:]]
            entries.append((core, *extra, s[a, c], hit[a, c], w / len(DEPTHS)))
    return stack(ref), stack(entries)


def train(examples, name, fold, log):
    ix = VARIANTS.index(name)
    start = time.perf_counter()
    use = sorted(b for b in examples if b % 4 != fold)
    if not set(use) <= set(titles("val")) or len(use) != (8 if fold == -1 else 6):
        raise ValueError("Wrong calibration population")

    def columns(b):
        v = examples[b]
        x = v[0] if not ix else np.column_stack([v[0], v[ix]])
        return (x, *v[-3:])

    x, off, y, w = stack([columns(b) for b in use])
    if not np.isfinite(x).all() or not np.isfinite(off).all() or np.min(w) <= 0:
        raise ValueError("Training sample invalid")
    model = CatBoostClassifier(
        iterations=156,
        depth=6,
        learning_rate=0.075,
        l2_leaf_reg=8.0,
        border_count=64,
        random_seed=1681,
        thread_count=2,
        loss_function="Logloss",
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(Pool(x, label=y.astype("i"), weight=w, baseline=off, thread_count=2))
    t = time.perf_counter()
    dest = model_path(name, fold)
    model.save_model(str(dest))
    after = CatBoostClassifier().load_model(str(dest))
    test = x[:: max(1, len(x) // 96)]
    np.testing.assert_array_equal(predict(after, test), predict(model, test))
    log.append(
        dict(
            name=name,
            fold=fold,
            books="-".join(map(str, use)),
            columns=x.shape[1],
            rows=len(x),
            positives=y.sum(),
            weight=w.sum(),
            seconds=t - start,
            sha256=digest(dest),
        )
    )
    print("tree", name, fold, len(x), round(t - start, 2), flush=True)


def predict(model, x):
    return model.predict(x, prediction_type="RawFormulaVal", thread_count=1)


def restore(fold=-1):
    verify("INFLUENCE-MODELS.sha256")
    entries = rows("models")
    models = {}
    for v in entries:
        if int(v["fold"]) != fold:
            continue
        name = v["name"]
        dest = model_path(name, fold)
        if digest(dest) != v["sha256"]:
            raise ValueError("Check learned parameters")
        if name == "ridge":
            models[name] = Linear.load(dest)
        else:
            models[name] = CatBoostClassifier().load_model(str(dest))
            if models[name].tree_count_ != (116 if name == "paid" else 156) or len(
                models[name].feature_names_
            ) != int(v["columns"]):
                raise ValueError("Different numerical model")
    adj = Adjust(models.pop("ridge"), models.pop("paid"))
    if set(models) != set(VARIANTS):
        raise ValueError("Incomplete panel")
    return adj, models


def main():
    for item in ("INFLUENCE-FIT", "INFLUENCE-FEATURES", "INFLUENCE-SAMPLES", "INFLUENCE-LEARN"):
        verify(item + ".sha256")
    DEST.mkdir(exist_ok=True)
    data = get("val")
    obs = obtain("val", data)
    meta = labels(data, "val")
    payments = {}
    entries = {}
    for b in titles("val"):
        payments[b], entries[b] = samples(data, obs, meta, b)
        print("samples", b, entries[b][0].shape, flush=True)
    rows = []
    ref = []
    for fold in FOLDS:
        fit(payments, TAG, fold, ref)
        v = ref[-1]
        for name, src in zip(("ridge", "paid"), weights(TAG, fold), strict=True):
            dest = model_path(name, fold)
            if dest != src:
                shutil.copyfile(src, dest)
            rows.append(
                dict(
                    name=name,
                    fold=fold,
                    books=v["books"],
                    columns=v["columns"],
                    rows=v["rows"],
                    positives=v["positives"],
                    weight=v["weight"],
                    seconds=v["ridge" if name == "ridge" else "tree"],
                    sha256=digest(dest),
                )
            )
        for key in VARIANTS:
            train(entries, key, fold, rows)
    if len(rows) != 30:
        raise ValueError("Wrong fit count")
    write("influence_models", rows)
    write("influence_reference", ref)


if __name__ == "__main__":
    main()

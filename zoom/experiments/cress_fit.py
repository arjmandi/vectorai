"""Freeze book-disjoint prior and single-response forecasts before acquisition policies."""

from time import perf_counter as clock

import numpy as np

from src.cress_fit import ORDER, predict, train, view
from src.cress_store import PAID, address, after, before, measures
from src.guten import check
from src.poppy_learn import target
from src.poppy_store import read
from src.poppy_value import FOLDS, folds
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def examples(split):
    ref = read("val_targets")
    items = []
    for j, (r, a, b) in enumerate(measures(split)):
        data = before(r, a)
        p = after(b, data)
        y = target(r, ref[j])[:, :2] if split == "val" else None
        book, mask = view(data, p, y, r["book"], PAID)
        items.append((a, b, book, mask))
    check(all(np.array_equal(item[3], mask) for item in items))
    return items, mask


def store(split, fold, entry, models):
    source, reply, item, allowed = entry
    t = clock()
    pred = predict(models, item.x, allowed)
    # A true masked retry, with the whole hidden measurement block replaced.
    first = item.x[:96].copy()
    first[:, ~allowed] = -111.0
    masked = predict(models, first, allowed)
    check(np.array_equal(pred[: len(first), 0], masked[:, 0]))
    f = address(item.code, "forecast")
    stamp = save(f, dict(prior=pred[:, 0], post=pred[:, 1], fields=np.asarray(item.fields)))
    return dict(
        split=split,
        book=item.code,
        fold=fold,
        source=source["sha"],
        reply=reply["sha"],
        rows=len(pred),
        fields=len(item.fields),
        paid=(~allowed).sum(),
        masked=len(first),
        seconds=clock() - t,
        bytes=f.stat().st_size,
        sha=stamp,
    )


def main():
    check_seals(
        "CRESS-FIT-PLAN",
        "CRESS-FIT-CODE",
        "POPPY-VALUE-CODE",
        "POPPY-LEARN-CODE",
        "POPPY-VAL-TARGETS",
    )
    rows = []
    validation, mask = examples("val")
    fields = validation[0][2].fields
    for fold in range(FOLDS + 1):
        t = clock()
        if fold == FOLDS:
            study = np.arange(len(validation))
        else:
            study, evaluate = folds(len(validation), fold)
        models = train([validation[i][2] for i in study], mask, fold == FOLDS)
        if fold == FOLDS:
            break
        for i in evaluate:
            rows.append(store("val", fold, validation[i], models))
        print(fold, len(study), len(rows), round(clock() - t, 2), flush=True)
    order = {record[2].code: i for i, record in enumerate(validation)}
    rows.sort(key=lambda t: order[t["book"]])
    check(len(rows) == 16 and all(t["fold"] == i % 4 for i, t in enumerate(rows)))
    write("cress_val_forecast", rows)
    import lightgbm as lgb

    files = []
    for h, name in enumerate(ORDER):
        for i in range(4):
            f = address("shared", f"model-{h}-{i}").with_suffix(".txt")
            files.append(dict(stage=name, target=i, bytes=f.stat().st_size, sha=digest(f)))
            restored = lgb.Booster(model_file=str(f))
            check(restored.num_trees() == models[h][i].num_trees() == 192)
            sample = validation[0][2].x[:99]
            if h == 0:
                sample = sample[:, mask]
            for r in (96, 192):
                check(
                    np.array_equal(
                        restored.predict(sample, num_iteration=r, num_threads=1),
                        models[h][i].predict(sample, num_iteration=r, num_threads=1),
                    )
                )
    write("cress_models", files)
    print("verified fits", len(files), len(rows), round(clock() - t, 2), flush=True)
    del validation
    rows = []
    for j, (r, a, b) in enumerate(measures("test")):
        data = before(r, a)
        paid = after(b, data)
        obj, m = view(data, paid, None, r["book"], PAID)
        check(np.array_equal(mask, m) and obj.code not in order)
        check(obj.fields == fields)
        rows.append(store("test", -1, (a, b, obj, m), models))
        if (j + 1) % 10 == 0:
            print("test", len(rows), flush=True)
    check(len(rows) == 60)
    write("cress_test_forecast", rows)
    print("verified", len(rows), sum(r["masked"] for r in rows))


if __name__ == "__main__":
    main()

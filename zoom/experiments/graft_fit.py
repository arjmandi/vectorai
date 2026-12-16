"""Reserve-only cross-fitting and first-reader purchases before opening any new full scores."""

import csv
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import DIR, canonical, intervals
from src.graft import PREDICT, bids, compare, key, pair, plans, purchase, tilt, variables, work
from src.revision_inputs import Design, entry
from src.rungs_signals import order
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .revision_fit import archived, estimator, fit_pair, holdouts, predict, prepare
from .tally_select import checks, data_for, frozen, read

HOME = DIR / "graft"
LOCK = HOME / "choices.npz"
CLASSES = ("empty", "name")


def table(name):
    with (RESULTS / f"graft_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def check():
    prepare()
    checks()
    for k in ("GRAFT-PLAN", "GRAFT-FIT-CODE", "TALLY-SELECTED"):
        verify(k + ".sha256")


def small(data, split):
    return [
        entry(r.x, [scores]) for r, scores in zip(data, archived(data, split, "ends"), strict=True)
    ]


def full(data, split, first):
    d = frozen()["count12"]
    if d.epoch != 4:
        raise ValueError("Check count snapshot")
    scores = read(data, split, d.epoch)
    return [pair(r.x, a, d, v) for r, a, v in zip(data, first, scores, strict=True)]


def save(name, model, registry, n):
    path = HOME / f"{name}.cbm"
    model.save_model(str(path))
    registry.append(
        dict(
            name=name,
            n=n,
            width=len(model.feature_names_),
            trees=model.tree_count_,
            size=path.stat().st_size,
            sha256=digest(path),
        )
    )


def reopen(name):
    path = HOME / f"{name}.cbm"
    (r,) = [r for r in table("models") if r["name"] == name]
    if digest(path) != r["sha256"]:
        raise ArithmeticError("Model changed")
    return CatBoostClassifier().load_model(str(path))


def calibrate(stage, rows, gold, fold, registry, audit):
    design = Design.from_rows(rows)
    labels = design.labels(gold)
    out = {}
    for i in range(5):
        val = fold == i
        train = ~val
        models = fit_pair(design, labels, train)
        post = predict(models, design, val)
        if out.keys() & post.keys() or not np.any(val):
            raise ArithmeticError("Partition changed")
        out.update(post)
        audit.append(
            dict(
                stage=stage,
                fold=i,
                train=train.sum(),
                score=val.sum(),
                train_names=train[design.owner].sum(),
                score_names=val[design.owner].sum(),
                positives=labels[1][val[design.owner]].sum(),
                empty=labels[0][val].sum(),
            )
        )
        print("fold", stage, i, len(out), flush=True)
    models = fit_pair(design, labels, np.ones(len(fold), bool))
    for k, m, y in zip(CLASSES, models, labels, strict=True):
        save(f"{stage}_{k}", m, registry, len(y))
    return [out[i] for i in range(len(fold))]


def train():
    data = data_for("reserve")
    gold = [canonical(r.x, intervals(r.tags)) for r in data]
    fold = holdouts(data)
    if len({(" ".join(r.x.words), i) for r, i in zip(data, fold, strict=True)}) != len(
        {" ".join(r.x.words) for r in data}
    ):
        raise ArithmeticError("Broken passage fold")
    registry = []
    audit = []
    first = small(data, "reserve")
    bill = np.asarray([work(r.x) for r in data], np.int64)
    calibrate("small", first, gold, fold, registry, audit)
    second = full(data, "reserve", first)
    post = calibrate("fused", second, gold, fold, registry, audit)
    targets = np.stack([compare(a.menu, b, y) for a, b, y in zip(first, post, gold, strict=True)])
    raw, alpha = tilt(targets)
    s, d, g, change = targets.sum(0)
    write(
        "graft_tilt",
        [
            dict(
                n=len(data),
                s=s,
                d=d,
                g=g,
                changed=int(change),
                raw=raw,
                alpha=alpha,
                fitted=(1 - alpha) * s - alpha * d,
                small=bill[:, 0].sum(),
                large=bill[:, 1].sum(),
            )
        ],
    )
    write("graft_folds", audit)
    inputs = variables(first, bill)
    models = []
    for name, y in zip(PREDICT, targets.T, strict=True):
        model = estimator(True, True).fit(inputs, y)
        save(name, model, registry, len(y))
        models.append(model)
    write("graft_models", registry)
    print("reserve", s, d, g, alpha, flush=True)
    return models, alpha


def lock(data, models, alpha):
    first = small(data, "valid")
    bill = np.asarray([work(r.x) for r in data], np.int64)
    rank = order(data)
    inputs = variables(first, bill)
    predicted = np.column_stack([m.predict(inputs, thread_count=1) for m in models])
    offers = bids(first, predicted, alpha)
    payload = dict(
        bill=bill, rank=rank, predicted=predicted, identity=identity(data), alpha=alpha, **offers
    )
    charges = []
    for spec in plans():
        size, f, r = spec
        result = purchase(bill, rank, offers[r], size, f, r == "digest")
        payload[key(spec)] = result.selected
        charges.append(
            dict(
                size=size,
                budget=f,
                rule=r,
                n=len(data),
                paid=result.selected.sum(),
                small=result.small,
                extra=result.extra,
                full=result.full,
                slack=result.slack,
                work=result.fraction,
                blocked=result.blocked,
                active=result.active,
            )
        )
    np.savez(LOCK, **payload)
    write("graft_charges", charges)
    write(
        "graft_lock",
        [
            dict(
                n=len(data),
                plans=len(charges),
                small_windows=bill[:, 4].sum(),
                large_windows=bill[:, 5].sum(),
                small_pieces=bill[:, 2].sum(),
                large_pieces=bill[:, 3].sum(),
                sha256=digest(LOCK),
            )
        ],
    )


def purchases(data):
    verify("GRAFT-LOCK.sha256")
    (row,) = table("lock")
    if row["sha256"] != digest(LOCK) or len(plans()) != int(row["plans"]):
        raise ArithmeticError("Changed allocation file")
    with np.load(LOCK, allow_pickle=False) as t:
        bill = t["bill"]
        rank = t["rank"]
        if (
            str(t["identity"]) != identity(data)
            or not np.array_equal(rank, order(data))
            or not np.array_equal(bill, [work(r.x) for r in data])
        ):
            raise ArithmeticError("Changed ordering or costs")
        paid = {}
        for spec in plans():
            size, f, r = spec
            chosen = t[key(spec)]
            again = purchase(bill, rank, t[r], size, f, r == "digest")
            if chosen.dtype != bool or not np.array_equal(again.selected, chosen):
                raise ArithmeticError("Different purchases")
            paid[spec] = chosen
        return bill, paid, float(t["alpha"]), t["predicted"]


def main():
    start = perf_counter()
    check()
    HOME.mkdir(exist_ok=True, parents=True)
    models, alpha = train()
    lock(data_for("valid"), models, alpha)
    print("locked", perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

"""Separate, leave-one-work-out models for each set of available answer options."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from src.data import key
from src.vertex_study import verify as sealed

from .common import write
from .damage_inputs import records, reference, response, verify
from .jury_inputs import HOME, PANELS, indices


def data_for(panel):
    original = {r["array"]: r for r in records("jury_inputs") if r["panel"] == panel}
    with np.load(HOME / (panel + ".npz")) as f:
        data = {k: f[k] for k in f}
    for k, v in data.items():
        expected = original.pop(k)
        if expected["shape"] != "x".join(map(str, v.shape)) or expected["digest"] != key(
            v.tobytes().hex()
        ):
            raise ValueError("A feature has changed")
    if original:
        raise ValueError("Missing arrays")
    return data


def truth(panel, ids):
    labels = dict(reference(panel))
    exact = {k: verify(panel, k, z, labels) for k, z in response(panel)}
    if set(ids) != set(exact) or len(ids) != len(set(ids)):
        raise ValueError("Panel mismatch")
    slots, _ = indices(panel)
    return np.array([[float(exact[k][j]) for j in slots] for k in ids])


def reg(multi):
    return CatBoostRegressor(
        loss_function="MultiRMSE" if multi else "RMSE",
        random_seed=58607,
        iterations=150,
        depth=5,
        learning_rate=0.065,
        l2_leaf_reg=6,
        border_count=64,
        bootstrap_type="No",
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def fit(x, y, train, hold):
    n = x.shape[0]
    multi = y.ndim == 3
    a = x[train].reshape(-1, x.shape[-1])
    b = y[train].reshape(-1, 2) if multi else y[train].reshape(-1)
    if train.shape != (n,) or not train.any() or not hold.any() or not np.array_equal(~train, hold):
        raise ValueError("Invalid training split")
    model = reg(multi)
    model.fit(a, b)
    if model.tree_count_ != 150:
        raise ValueError("Unexpected tree count")
    z = x[hold].reshape(-1, x.shape[-1])
    pred = model.predict(z, thread_count=1)
    return pred.reshape((hold.sum(), *y.shape[1:]))


def estimate(panel, data, grades):
    _, (i, j) = indices(panel)
    book = data["ids"] // 100000
    targets = {
        "single": grades,
        "pair": np.stack([grades[:, i], grades[:, j]], axis=2),
        "change": grades[:, j] - grades[:, i],
    }
    out = {k: np.full_like(v, np.nan) for k, v in targets.items()}
    for work in np.unique(book):
        hold = book == work
        train = ~hold
        if len(set(book[train])) != 18 or np.intersect1d(book[hold], book[train]).size:
            raise ValueError("Work overlap")
        for task, y in targets.items():
            t = perf_counter()
            x = data["single" if task == "single" else "pairs"]
            v = fit(x, y, train, hold)
            out[task][hold] = v
            yield dict(
                panel=panel,
                book=int(work),
                kind=task,
                train_q=int(train.sum()),
                check_q=int(hold.sum()),
                rows=int(train.sum() * x.shape[1]),
                features=x.shape[-1],
                seconds=perf_counter() - t,
                digest=sha256(v.tobytes()).hexdigest(),
            )
        print(panel, work, int(hold.sum()), flush=True)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Forecast missing")
    np.savez(HOME / (panel + "-fit.npz"), ids=data["ids"], **out)


def main():
    for name in ("JURY", "JURY-INPUTS", "JURY-FIT-CODE"):
        sealed(name + ".sha256")
    stats = []
    for panel in PANELS:
        data = data_for(panel)
        y = truth(panel, data["ids"])
        if (y[data["empty"]] != 0).any():
            raise ValueError("An empty bag had a nonzero score")
        stats.extend(estimate(panel, data, y))
    write("jury_folds", stats)


if __name__ == "__main__":
    main()

"""No-review completion models fitted on cross-fitted training-title priors."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.arrival import conditional, decode, features, prefix, prefix_targets
from src.fragment_rank import marks

from .common import write
from .fragment_fit import rows
from .hop_data import titles
from .race_data import HOME, Volume, gold

LAWS = ("gain", "cdf", "hazard")
SEED = 35451


def weights(name, index):
    return HOME / f"arrival-{name}-{index}.cbm"


def result(j):
    return HOME / f"arrival-{j}.npz"


def design(d):
    c = d.words[d.ids]
    order = prefix(d.prior, c)
    f = features(d.prior, c, order, rows(d.j, "full"))
    return f, order


def fitting(j):
    if j not in titles("train"):
        raise ValueError("Use cross-fitted inputs")
    d = Volume(j)
    f, order = design(d)
    loc, hit, need = marks(gold(j), d.ids)
    u = np.take_along_axis(hit, order[loc], axis=1)
    # Distinct and unique annotated positions. Use actual hit order for bit codes.
    event = np.where(u, 1 << np.maximum(0, u.cumsum(1) - 1), 0).astype("u1")
    return f[loc], prefix_targets(event, need)


def fit():
    start = time.perf_counter()
    x, y = [np.concatenate(v) for v in zip(*[fitting(j) for j in titles("train")], strict=True)]
    rec = []
    a = time.perf_counter()
    n, t, d = x.shape
    print("prepared", n, t, d, a - start, flush=True)
    for name in LAWS:
        u, weight = conditional(y)
        if name == "gain":
            u = np.diff(y, axis=1, prepend=0.0)
            weight = np.ones_like(y)
        if name == "cdf":
            u = y
            weight = np.broadcast_to(((1 + np.arange(t)) ** -0.5)[None, :, None], y.shape)
        for k in (0, 1):
            t0 = time.perf_counter()
            sel = weight[:, :, k] > 0
            net = (CatBoostRegressor if name == "cdf" else CatBoostClassifier)(
                iterations=210,
                depth=6,
                border_count=80,
                learning_rate=0.075,
                random_seed=SEED,
                verbose=False,
                allow_writing_files=False,
                thread_count=2,
                loss_function="RMSE" if name == "cdf" else "CrossEntropy",
            )
            net.fit(x[sel], u[:, :, k][sel], sample_weight=weight[:, :, k][sel])
            net.save_model(str(weights(name, k)))
            rec.append(
                dict(
                    law=name,
                    target=k,
                    requests=n,
                    examples=sel.sum(),
                    columns=d,
                    prepare=a - start,
                    train=time.perf_counter() - t0,
                    bytes=weights(name, k).stat().st_size,
                )
            )
            write("allot_fit", rec)
            print(name, k, rec[-1], flush=True)


def predict(part):
    net = {
        (name, k): (CatBoostRegressor if name == "cdf" else CatBoostClassifier)().load_model(
            str(weights(name, k))
        )
        for name in LAWS
        for k in (0, 1)
    }
    records = []
    for j in titles(part):
        d = Volume(j)
        start = time.perf_counter()
        x, order = design(d)
        sources = time.perf_counter() - start
        raw = {}
        for name in LAWS:
            start = time.perf_counter()
            what = "RawFormulaVal" if name == "cdf" else "Probability"
            vals = []
            for k in (0, 1):
                v = net[name, k].predict(
                    x.reshape(-1, x.shape[-1]), prediction_type=what, thread_count=1
                )
                if v.ndim == 2:
                    v = v[:, -1]
                vals.append(v.reshape(order.shape))
            raw[name] = decode(np.stack(vals, 2), name)
            records.append(
                dict(
                    book=j,
                    n=len(x),
                    method=name,
                    setup=sources,
                    seconds=time.perf_counter() - start,
                )
            )
        np.savez(result(j), order=order, **raw)
        write("allot_prediction_" + part, records)
        print(j, len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["fit", "val", "test"])
    a = p.parse_args()
    if a.part == "fit":
        fit()
    else:
        predict(a.part)

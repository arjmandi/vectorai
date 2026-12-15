"""Normalize unfamiliar late-interaction responses without inspecting hidden candidates."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.guide_rank import (
    CHEAP,
    block,
    channel,
    collect,
    contrast,
    describe,
    guide_pressure,
    guides,
)

from .common import write
from .hop_data import titles
from .volume_data import BASE, full
from .volume_features import target

POWER = {"bare": 1.0, "base": 0.5, "guide": 0.5, "pop": 1.0, "unit": 0.0, "seen": 0.5}


def inputs(j):
    book = full(j)
    with np.load(BASE / f"scores-{j}.npz") as f:
        # Keep the original ranking and every unobserved neural response out of this stage.
        x = block({k: f[k] for k in CHEAP})
    lengths = np.asarray([len(t.split()) for t in book["docs"]])
    queries = np.asarray([(len(t.split()), t.lower().count(" and ")) for t in book["questions"]])
    extra = np.empty((*x.shape[:2], 4), "f")
    extra[..., 0] = lengths
    extra[..., 1] = lengths / lengths.mean()
    extra[..., 2:] = queries[:, None]
    cheap = np.concatenate((extra, x), axis=-1)
    ids = guides(cheap[..., -4], lengths)
    with np.load(BASE / f"colbert-{j}.npz") as f:
        v = f["tokens"]
        size = f["doclength"]
    # All other normalization is conditional on these exact observations.
    marks = collect(v, ids)
    local = channel(marks[:, :12], marks[:, 12:])
    omniscient = channel(marks[:, :12], v)
    return cheap, ids, v, local, omniscient, size


def sample(j, z, v):
    n, m = z.shape[:2]
    y = target(j, np.broadcast_to(np.arange(m), (n, m)))
    cover = y > 0
    for s, k in ((z[..., -4], 64), (z[..., 4], 12), (z[..., 8], 12), (v.sum(-1, dtype="f"), 48)):
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        cover[np.arange(n)[:, None], idx] = True
    rng = np.random.default_rng(55091 + j)
    fields = []
    for i in range(n):
        if y[i, 0] < 0:
            continue
        mandatory = np.flatnonzero(cover[i])
        rest = np.flatnonzero(~cover[i])
        draw = rng.choice(rest, 64, replace=False)
        idx = np.r_[mandatory, draw]
        w = np.r_[np.ones(len(mandatory)), np.full(len(draw), len(rest) / len(draw))]
        assert w.sum() == m
        fields.append(np.column_stack([np.full(len(idx), i), idx, y[i, idx], w]))
    a, b, label, cost = np.vstack(fields).T
    return a.astype(int), b.astype(int), label.astype("i1"), cost.astype("f")


def selected(j):
    z, ids, v, local, omniscient, size = inputs(j)
    a, b, y, w = sample(j, z, v)
    x = z[a, b]

    def design(params):
        return contrast(v[a, b][:, None], tuple(t[a] for t in params))[:, 0]

    return x, design(local), design(omniscient), y, w


def file(key):
    return OUT / f"guide-{key}.cbm"


def fit():
    start = time.perf_counter()
    parts = []
    for j in titles("train"):
        parts.append(selected(j))
        print(j, len(parts[-1][-1]), round(time.perf_counter() - start, 1), flush=True)
    x, r, wider, y, w = (np.concatenate(item) for item in zip(*parts, strict=True))
    del parts
    records = []
    for key, power in POWER.items():
        t = time.perf_counter()
        if key in ("bare", "base"):
            z = x
        else:
            z = describe(x, wider if key == "seen" else r)
        price = w**power
        model = CatBoostClassifier(
            iterations=210,
            depth=6,
            learning_rate=0.105,
            l2_leaf_reg=6.0,
            loss_function="Logloss",
            random_seed=701805,
            verbose=False,
            allow_writing_files=False,
            thread_count=3,
            random_strength=0.5,
            border_count=128,
        )
        model.fit(z, y, sample_weight=price / price.mean())
        model.save_model(str(file(key)))
        records.append(
            dict(
                name=key,
                exponent=power,
                n=len(y),
                positive=int(y.sum()),
                width=z.shape[1],
                seconds=time.perf_counter() - t,
                bytes=file(key).stat().st_size,
            )
        )
        print(records[-1], flush=True)
        del z
    write("guide_fit", records)


def dest(j):
    return BASE / f"guide-{j}.npz"


def predict(part):
    learners = {k: CatBoostClassifier().load_model(str(file(k))) for k in POWER}
    rows = []
    for j in titles(part):
        s = time.perf_counter()
        z, ids, v, local, omniscient, size = inputs(j)
        n, m = z.shape[:2]
        data = {k: np.empty((n, m), "f") for k in (*POWER, "sum")}
        step = max(1, 30000 // m)
        init = time.perf_counter() - s
        for lo in range(0, n, step):
            ix = slice(lo, lo + step)
            x = z[ix]
            response = contrast(v[ix], tuple(t[ix] for t in local))
            data["sum"][ix] = guide_pressure(x[..., -4], response)
            y = describe(x, response)
            for k, net in learners.items():
                if k in ("bare", "base"):
                    tmp = x
                elif k == "seen":
                    tmp = describe(x, contrast(v[ix], tuple(t[ix] for t in omniscient)))
                else:
                    tmp = y
                value = net.predict(
                    tmp.reshape(-1, tmp.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
                )
                data[k][ix] = value.reshape(tmp.shape[:2])
            del tmp, x, y, response
        assert all(np.isfinite(a).all() for a in data.values())
        np.savez(dest(j), anchors=ids, sizes=size, **data)
        rows.append(dict(book=j, n=n, paragraphs=m, setup=init, seconds=time.perf_counter() - s))
        print(j, round(rows[-1]["seconds"], 1), flush=True)
        del z, v, data, local, omniscient
    write(f"guide_predict_{part}", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        else:
            assert job in ("val", "test")
            predict(job)

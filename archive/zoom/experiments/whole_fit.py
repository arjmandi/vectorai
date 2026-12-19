"""Train unrestricted whole-volume relevance without a fixed proposal cutoff."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.whole_rank import block, calc, cheap_signals

from .common import write
from .hop_data import titles
from .volume_data import BASE, full
from .volume_features import target

ARMS = ("base", "plain", "late", "full", "no_size")


def source(j):
    book = full(j)
    with np.load(BASE / f"bge-{j}.npz") as f:
        z = cheap_signals(book["questions"], book["docs"], f["scores"], f["raw"] @ f["d"].T)
    with np.load(BASE / f"colbert-{j}.npz") as f:
        v = f["tokens"]
        size = f["doclength"]
    return z, v, size


def sample(j, z, v):
    """All positives, high cheap and late negatives, plus a weighted sample of the rest."""
    n, m = z.shape[:2]
    all_idx = np.broadcast_to(np.arange(m), (n, m))
    y = target(j, all_idx)
    selected = y > 0
    assert min(n, m) > 0
    for s, k in ((z[..., 19], 48), (z[..., 4], 16), (z[..., 9], 16), (v.sum(-1, dtype="f"), 48)):
        idx = np.argpartition(-s, min(k, m) - 1, axis=1)[:, :k]
        selected[np.arange(n)[:, None], idx] = True
    rng = np.random.default_rng(55091 + j)
    weight = selected.astype("f")
    for row in range(n):
        if y[row, 0] < 0:
            weight[row] = 0
            continue
        ignored = np.flatnonzero(~selected[row])
        if len(ignored):
            draw = rng.choice(ignored, min(64, len(ignored)), replace=False)
            weight[row, draw] = len(ignored) / len(draw)
            assert np.all(y[row, draw] == 0)
        np.testing.assert_allclose(weight[row].sum(), m, rtol=2.0e-6)
    mask = weight > 0
    return z[mask], v[mask], y[mask], weight[mask]


def model(arm):
    return OUT / f"volume-{arm}.cbm"


def fit():
    start = time.perf_counter()
    parts = []
    records = []
    for j in titles("train"):
        z, v, _ = source(j)
        row = sample(j, z, v)
        parts.append(row)
        print(j, len(row[2]), int(row[2].sum()), round(time.perf_counter() - start, 1), flush=True)
        del z, v
    z, v, y, w = (np.concatenate(item) for item in zip(*parts, strict=True))
    del parts
    assert np.unique(y).tolist() == [0, 1] and np.all(w[y == 1] == 1)
    for arm in ARMS:
        t = time.perf_counter()
        x = block(z, v, arm)
        cb = CatBoostClassifier(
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
        cb.fit(x, y, sample_weight=w / w.mean())
        cb.save_model(str(model(arm)))
        out = dict(
            arm=arm,
            n=len(y),
            positive=int(y.sum()),
            total=int(w.sum(dtype="d").round()),
            width=x.shape[1],
            seconds=time.perf_counter() - t,
            bytes=model(arm).stat().st_size,
        )
        records.append(out)
        print(out, flush=True)
    write("whole_fit", records)


def path(j):
    return BASE / f"whole-{j}.npz"


def predict(part):
    learners = {k: CatBoostClassifier().load_model(str(model(k))) for k in ARMS}
    records = []
    for j in titles(part):
        s = time.perf_counter()
        z, v, size = source(j)
        data = {"sizes": size}
        row = dict(book=j, questions=len(z), docs=len(size), setup=time.perf_counter() - s)
        for k, net in learners.items():
            t = time.perf_counter()
            out = []
            step = max(1, 32000 // z.shape[1])
            for i in range(0, len(z), step):
                a = block(z[i : i + step], v[i : i + step], k)
                out.append(calc(net, a))
            data[k] = np.vstack(out)
            assert np.isfinite(data[k]).all()
            row[k] = time.perf_counter() - t
        records.append(row)
        np.savez(path(j), **data)
        del v, z, data
        print(j, round(time.perf_counter() - s, 2), flush=True)
    write(f"whole_predict_{part}", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        else:
            assert job in ("val", "test")
            predict(job)

"""Train four passage scorers on earlier complete editions. Save only evaluation scratch."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.acquire_rank import EXPERTS, LEXICAL, background, combine, expensive, lexical
from src.data import OUT
from src.whole_rank import calc

from .common import write
from .hop_data import titles
from .volume_data import BASE, full
from .volume_features import target


def source(j):
    book = full(j)
    sizes = np.asarray([len(t.split()) for t in book["docs"]])
    with np.load(BASE / f"scores-{j}.npz") as f:
        lex, anchor = lexical({k: f[k] for k in LEXICAL}, sizes, book["questions"])
        dense = np.stack([f["dense"], f["raw"]], axis=-1)
    with np.load(BASE / f"colbert-{j}.npz") as f:
        late, latefee = f["tokens"], f["doclength"]
    with np.load(BASE / f"bge-{j}.npz") as f:
        densefee = f["doclength"]
    return lex, anchor, dense, late, sizes, densefee, latefee


def sample(j, z, d, v):
    n, m = z.shape[:2]
    y = target(j, np.broadcast_to(np.arange(m), (n, m)))
    cover = y > 0
    for s, k in (
        (z[..., -6], 96),
        (z[..., 4], 16),
        (z[..., 10], 16),
        (d[..., 0], 48),
        (v.sum(-1, dtype="f"), 48),
    ):
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        cover[np.arange(n)[:, None], idx] = True
    w = cover.astype("f")
    rng = np.random.default_rng(97493 + j)
    for i in range(n):
        if y[i, 0] < 0:
            w[i] = 0
            continue
        hidden = np.flatnonzero(~cover[i])
        if len(hidden):
            draw = rng.choice(hidden, min(len(hidden), 96), replace=False)
            w[i, draw] = len(hidden) / len(draw)
            assert not y[i, draw].any()
        assert abs(float(w[i].sum()) - m) < 0.01
    a, b = np.nonzero(w)
    return a, b, y[a, b], w[a, b]


def training(j):
    x, anchor, d, v, *_ = source(j)
    a, b, y, w = sample(j, x, d, v)

    def take(z, key):
        params = tuple(m[a] for m in background(z, anchor))
        return expensive(z[a, b, None], params, key)[:, 0]

    return x[a, b], take(d, "dense"), take(v, "late"), y, w


def file(key):
    return OUT / f"acquire-{key}.cbm"


def fit():
    start = time.perf_counter()
    parts = []
    for j in titles("train"):
        parts.append(training(j))
        print("train", j, len(parts[-1][-1]), round(time.perf_counter() - start, 1), flush=True)
    x, d, v, y, w = (np.concatenate(z) for z in zip(*parts, strict=True))
    del parts
    records = []
    for key in ("lex", *EXPERTS):
        t = time.perf_counter()
        z = combine(x, d, v, key)
        model = CatBoostClassifier(
            iterations=245,
            depth=6,
            learning_rate=0.102,
            l2_leaf_reg=6.0,
            loss_function="Logloss",
            random_seed=7954,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_strength=0.5,
            border_count=128,
        )
        model.fit(z, y, sample_weight=w / w.mean())
        model.save_model(str(file(key)))
        records.append(
            dict(
                name=key,
                n=len(y),
                positive=int(y.sum()),
                total=w.astype("d").sum(),
                width=z.shape[1],
                seconds=time.perf_counter() - t,
                bytes=file(key).stat().st_size,
            )
        )
        print(records[-1], flush=True)
        del z
    write("acquire_fit", records)


def path(j):
    return BASE / f"acquire-stage-{j}.npz"


def predict(part):
    learners = {k: CatBoostClassifier().load_model(str(file(k))) for k in ("lex", *EXPERTS)}
    records = []
    for j in titles(part):
        s = time.perf_counter()
        x, ids, d, v, sizes, densefee, latefee = source(j)
        n, m = x.shape[:2]
        data = {k: np.empty((n, m), "f") for k in learners}
        step = max(1, 32000 // m)
        dd, vv = background(d, ids), background(v, ids)
        for a in range(0, n, step):
            ix = slice(a, a + step)
            h = expensive(d[ix], tuple(t[ix] for t in dd), "dense")
            u = expensive(v[ix], tuple(t[ix] for t in vv), "late")
            for key, net in learners.items():
                scores = calc(net, combine(x[ix], h, u, key))
                data[key][ix] = scores
        assert all(np.isfinite(y).all() for y in data.values())
        np.savez(path(j), anchor=ids, sizes=sizes, densefee=densefee, latefee=latefee, **data)
        records.append(dict(book=j, n=n, paragraphs=m, seconds=time.perf_counter() - s))
        print(j, round(records[-1]["seconds"], 1), flush=True)
        del x, d, v, dd, vv, data
    write(f"acquire_predict_{part}", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        else:
            predict(job)

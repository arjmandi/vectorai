"""Original source addresses only. The sentence reader observes no supporting-fact metadata."""

import csv
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS, key
from src.sentence_support import compile_pool, pair_features

from .common import write


def raw(split):
    src = (
        [CACHE / "hotpot.parquet"]
        if split == "test"
        else [CACHE / (f"hotpot_train{i}.parquet") for i in [0, 1]]
    )
    with (RESULTS / f"hot_{split}_ids.csv").open() as f:
        sample = [r["id"] for r in csv.DictReader(f)]
    if split == "hold":
        sample = sample[:4096]
    selected = set(sample)
    j = 0
    for path in src:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128, columns=["id", "question", "context", "supporting_facts"]
        ):
            ok = [i for i, t in enumerate(batch.column("id").to_pylist()) if t in selected]
            if not ok:
                continue
            for d in batch.take(ok).to_pylist():
                titles = d["context"]["title"]
                sents = d["context"]["sentences"]
                order = sorted(range(len(titles)), key=lambda i: key(titles[i]))
                titles = [titles[i] for i in order]
                bodies = [sents[i] for i in order]
                fact = d["supporting_facts"]
                marked = set(zip(fact["title"], fact["sent_id"], strict=True))
                assert d["id"] == sample[j]
                yield j, d["id"], d["question"], titles, bodies, marked
                j += 1
    assert j == len(selected)


def fit():
    if (OUT / "sentence.cbm").exists():
        return
    s = time.perf_counter()
    xs = []
    ys = []
    for row, _ident, q, titles, bodies, marked in raw("fit"):
        which = [titles.index(t) for t in sorted({s[0] for s in marked})]
        pool = compile_pool(q, titles, bodies)
        for i, j in [which, which[::-1]]:
            a = pair_features(pool, i, j)
            y = np.array([(titles[i], k) in marked for k in range(len(a))], dtype="i1")
            xs.append(a)
            ys.append(y)
        if (row + 1) % 2048 == 0:
            print("sentence fit", row + 1, round(time.perf_counter() - s, 1), flush=True)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    model = CatBoostClassifier(
        iterations=350,
        depth=7,
        learning_rate=0.13,
        loss_function="Logloss",
        thread_count=3,
        random_seed=384,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y)
    model.save_model(str(OUT / "sentence.cbm"))
    print("trained", x.shape, y.sum(), round(time.perf_counter() - s, 1), flush=True)


def build(split):
    target = CACHE / f"support-{split}.npz"
    if target.exists():
        return
    model = CatBoostClassifier().load_model(str(OUT / "sentence.cbm"))
    pairs = np.load(CACHE / f"joint-pair-{split}.npz")
    ij = pairs["pairs"]
    sz = pairs["lengths"]
    prior = pairs["prior"]
    meta = []
    ix = []
    seg = []
    sents = []
    buf = []
    values = []
    s = time.perf_counter()

    def flush():
        raw = np.concatenate(buf)
        z = model.predict(raw, prediction_type="RawFormulaVal", thread_count=1)
        values.append(z)
        buf.clear()

    for row, ident, q, titles, bodies, marked in raw(split):
        pool = compile_pool(q, titles, bodies)
        offset = np.r_[0, np.cumsum(list(map(len, bodies)))]
        label = np.array(
            [
                (t, j) in marked
                for t, body in zip(titles, bodies, strict=True)
                for j in range(len(body))
            ],
            "i1",
        )
        lengths = np.array([len(t.split()) for page in bodies for t in page])
        pos = np.concatenate([np.arange(len(page)) for page in bodies])
        sents.append(np.column_stack([pool[-1], lengths, pos, label]))
        ok = False
        top = False
        for k, (i, j) in enumerate(ij[row, : sz[row]]):
            names = {titles[i], titles[j]}
            is_correct = {v[0] for v in marked} == names
            ok |= is_correct
            top |= is_correct and k == 0
            for a, b in [(i, j), (j, i)]:
                buf.append(pair_features(pool, a, b))
                idx = np.arange(offset[a], offset[a + 1])
                ix.append(idx)
                seg.append(len(idx))
        meta.append(
            dict(
                id=ident,
                n=int(offset[-1]),
                gold=len(marked),
                located=int(label.sum()),
                pairs=int(sz[row]),
                pair=int(top),
                top4=int(ok),
            )
        )
        if (row + 1) % 128 == 0:
            flush()
        if (row + 1) % 1024 == 0:
            print("support", split, row + 1, round(time.perf_counter() - s, 1), flush=True)
    if buf:
        flush()
    n = len(meta)
    np.savez(
        target,
        prior=prior[:n],
        lengths=sz[:n],
        sents=np.concatenate(sents),
        ptr=np.cumsum([0] + [r["n"] for r in meta]),
        truth=[r["gold"] for r in meta],
        scores=np.concatenate(values),
        indices=np.concatenate(ix),
        slices=np.cumsum([0] + seg),
    )
    write("support_" + split + "_inventory", meta)
    print(
        split,
        n,
        "addresses",
        sum(r["n"] for r in meta),
        "invalid",
        sum(r["gold"] - r["located"] for r in meta),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "fit":
            fit()
        else:
            build(s)

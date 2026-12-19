import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, squad
from src.index import BM, features, hybrid, pack, sorted_prior, terms, top, unpack


def build(split):
    d = squad(split)
    bm = BM(d.docs)
    doc = np.load(CACHE / f"{split}-bge-docs.npy")
    qs = np.load(CACHE / f"{split}-bge-queries.npy")
    code = unpack(pack(doc))
    rows = []
    for i in range(0, len(qs), 512):
        q = qs[i : i + 512]
        requests = d.queries[i : i + 512]
        words = bm.score(requests)
        assert np.allclose(words[0], bm.single(requests[0]), atol=1e-4)
        full = q @ doc.T
        dense = q @ code.T
        idx, f = features(dense, words, bm.length, np.array([len(terms(t)) for t in requests]))
        base = {
            name: top(s, 24)
            for name, s in [
                ("bm", words),
                ("bge", full),
                ("quant", dense),
                ("hybrid", hybrid(full, words)),
                ("mixed", hybrid(dense, words)),
            ]
        }
        assert np.array_equal(idx, base["mixed"])
        rows.append(dict(**base, idx=idx, f=f))
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}


def rank(split, report=True):
    p = CACHE / f"{split}-candidates.npz"
    if not p.exists():
        t = time.perf_counter()
        values = build(split)
        print(split, "prepare", time.perf_counter() - t, flush=True)
        np.savez(p, **values)
    a = np.load(p)
    idx, f = a["idx"], a["f"]
    path = OUT / "prior.cbm"
    if not path.exists():
        if split != "fit":
            raise RuntimeError("Run fit split first")
        y = (idx == squad(split).labels[:, None]).reshape(-1).astype(int)
        model = CatBoostClassifier(
            iterations=180,
            depth=6,
            learning_rate=0.13,
            loss_function="Logloss",
            random_seed=145,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(f.reshape(-1, f.shape[-1]), y)
        model.save_model(str(path))
    model = CatBoostClassifier().load_model(str(path))
    order, prior = sorted_prior(model, f)
    out = {name: a[name] for name in ["bm", "bge", "quant", "hybrid", "mixed"]}
    out["prior"] = np.take_along_axis(idx, order, axis=1)
    if report:
        y = squad(split).labels
        for name, ids in out.items():
            print(
                split,
                name,
                *[
                    round((ids[:, :n] == y[:, None]).any(axis=1).mean() * 100, 2)
                    for n in (1, 2, 4, 8, 24)
                ],
                flush=True,
            )
    np.savez(CACHE / f"{split}-rank.npz", **out, b=prior)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        rank(s, s != "test")

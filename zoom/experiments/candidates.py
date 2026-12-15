"""Counterfactual candidate outcomes for policy replay. Timing is done separately."""

import argparse
import time

import numpy as np

from src.data import CACHE, key, squad
from src.read import SpanReader


def sample(d, n):
    if n <= 0:
        return np.arange(len(d.queries))
    return np.array(sorted(range(len(d.queries)), key=lambda i: key("sample:" + d.ids[i]))[:n])


def store_file(split, model):
    return CACHE / f"{split}-{model}-cache.npz"


def indices(d, split, model, n, methods, k):
    ranking = np.load(CACHE / f"{split}-rank.npz")
    ix = sample(d, n)
    mask = np.zeros((len(d.queries), len(d.docs)), dtype=bool)
    for name in methods:
        ids = ranking[name] if name in ranking else np.load(CACHE / f"{split}-{name}.npy")
        mask[ix[:, None], ids[ix, :k]] = True
    return mask


def run(split, model, methods, k, n, batch):
    d = squad(split)
    mask = indices(d, split, model, n, methods, k)
    path = store_file(split, model)
    recs = []
    if path.exists():
        recs.append(np.load(path)["values"])
        mask[tuple(recs[0][:, :2].astype(int).T)] = False
    queries, pages = np.where(mask)
    print(split, model, len(queries), "new pairs", flush=True)
    if not len(queries):
        return
    if model in ["reader", "roberta"]:
        f = SpanReader(model)
    else:
        from src.net import Net

        network = Net(model)

        def f(pairs, b):
            return network.batch(pairs, n=b, limit=384)[:, None]

    t = time.perf_counter()
    for start in range(0, len(queries), 800):
        end = min(start + 800, len(queries))
        idx = queries[start:end]
        ids = pages[start:end]
        pairs = [(d.queries[i], d.docs[j]) for i, j in zip(idx, ids, strict=True)]
        out = f(pairs, batch)
        assert np.isfinite(out).all()
        recs.append(np.column_stack([idx, ids, out]).astype("f"))
        if not start or (start // 800) % 5 == 4 or end == len(queries):
            elapsed = time.perf_counter() - t
            print(
                split,
                model,
                end,
                round(elapsed, 2),
                round(1000 * elapsed / end, 3),
                "ms per pair",
                flush=True,
            )
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp, values=np.concatenate(recs))
            tmp.replace(path)


def get(split, model, rows, ids):
    extension = np.load(store_file(split, model))["values"]
    width = 100000
    pairs = extension[:, 0].astype(np.int64) * width + extension[:, 1].astype(np.int64)
    order = pairs.argsort()
    queries = np.asarray(rows, dtype=np.int64)[:, None] * width + ids
    p = order[np.searchsorted(pairs[order], queries)]
    if not np.all(pairs[p] == queries):
        raise ValueError(("missing observations", split, model))
    return extension[p][:, :, 2:]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("model")
    p.add_argument("--methods", nargs="+", default=["prior"])
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    run(**{("k" if k == "depth" else k): v for k, v in vars(p.parse_args()).items()})

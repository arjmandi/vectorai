"""Reproducible dense, late-interaction and cross-encoder evidence scores."""

import sys
import time

import numpy as np

from src.data import CACHE
from src.index import BM, pack, unpack

from .evidence_data import papers


def column(split, method, arr):
    return CACHE / f"ev-{split}-{method}-{arr}.npy"


def group_indices(data):
    d = q = p = 0
    for s in data:
        n, m = len(s.docs), len(s.requests)
        yield s, slice(d, d + n), slice(q, q + m), slice(p, p + n * m)
        d += n
        q += m
        p += n * m


def maxsim(doc, queries):
    offsets = np.cumsum([0] + [len(m) for m in doc])
    v = np.concatenate(doc)
    a = queries.reshape(-1, queries.shape[-1])
    out = []
    for i in range(0, len(a), 128):
        scores = a[i : i + 128] @ v.T
        out.append(np.maximum.reduceat(scores, offsets[:-1], axis=1))
    return np.concatenate(out).reshape(len(queries), queries.shape[1], -1).sum(axis=1)


def compute(split, method):
    from src.net import Net, late_vectors

    name = column(split, method, "values")
    if name.exists():
        return
    start = time.perf_counter()
    data = papers(split)
    print(split, method, len(data), "collections", flush=True)
    scores = []
    net = Net(method)
    if method == "bge":
        docs = [text for s in data for text in s.docs]
        requests = [text for s in data for text in s.requests]
        for texts, what, isq in [(docs, "docs", False), (requests, "queries", True)]:
            p = column(split, method, what)
            if p.exists():
                continue
            under = []
            for j in range(0, len(texts), 1024):
                under.append(net.embed(texts[j : j + 1024], query=isq, batch=64 if isq else 16))
                if j % 4096 == 0:
                    print(split, method, what, j, round(time.perf_counter() - start, 2), flush=True)
            np.save(p, np.concatenate(under))
        d, q = [np.load(column(split, method, v)) for v in ["docs", "queries"]]
        packed = unpack(pack(d))
        for s, dr, qr, _ in group_indices(data):
            full = q[qr] @ d[dr].T
            bm = BM(s.docs).score(s.requests)
            scores.append(np.stack([bm, full, q[qr] @ packed[dr].T], axis=-1).reshape(-1, 3))
        result = np.concatenate(scores)
    elif method == "colbert":
        for k in range(0, len(data), 16):
            group = data[k : k + 16]
            doc = late_vectors(net, [t for p in group for t in p.docs])
            q = late_vectors(net, [t for p in group for t in p.requests], True)
            for _, dr, qr, _ in group_indices(group):
                scores.append(maxsim(doc[dr], q[qr]).ravel())
            if k % 64 == 0:
                print(split, method, k, round(time.perf_counter() - start, 2), flush=True)
        result = np.concatenate(scores)
    else:
        pairs = [(q, p) for s in data for q in s.requests for p in s.docs]
        partial = column(split, method, "partial")
        begin = 0
        if partial.exists():
            scores = [np.load(partial)]
            begin = len(scores[0])
        for k in range(begin, len(pairs), 1024):
            scores.append(net.batch(pairs[k : k + 1024], n=24, limit=384))
            if k % 5120 == 0 or k == begin:
                print(
                    split, method, k, len(pairs), round(time.perf_counter() - start, 2), flush=True
                )
                np.save(partial, np.concatenate(scores))
        result = np.concatenate(scores)
    assert np.isfinite(result).all()
    np.save(name, result)
    print("done", split, method, result.shape, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        for model in ["bge", "colbert", "ettin"]:
            compute(s, model)

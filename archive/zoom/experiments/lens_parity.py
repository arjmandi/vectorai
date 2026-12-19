"""Independent PyTorch versus MLX forecasts. Check IDs, logits, anchor choices and INT8 drift."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.aperture import Head, encode, predict, restore, save
from src.data import CACHE, squad
from src.net import Net
from src.pointer import anchors

from .aperture_eval import HOME
from .common import write


def verify(split, n, tag="main", device="gpu"):
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    panel = squad(split)
    rows = np.random.default_rng(9541).choice(len(panel.queries), size=n, replace=False)
    with np.load(HOME / f"{split}_posterior_{tag}.npz") as f:
        ids = f["ids"][rows]
        pos, log = f["ptr"], f["logit"]
        known = f["evidence"][rows]
    docs, local = np.unique(ids, return_inverse=True)
    local = local.reshape(n, 8)
    queries = [panel.queries[j] for j in rows]
    texts = [panel.docs[j] for j in docs]
    serial = (8 * rows[:, None] + np.arange(8)).ravel()
    expected = [log[pos[r] : pos[r + 1]].astype("f") for r in serial]
    actual = np.concatenate([anchors(x[None]) for x in expected]).reshape(n, 8, 6)
    with np.load(CACHE / f"{split}-rank.npz") as f:
        assert np.array_equal(f["prior"][rows, :8], ids)
        prior = f["b"][rows, :8]
    gold = (prior + 2 * known).argmax(1)
    results = []
    for dtype in ("float32", "float16"):
        begin = time.perf_counter()
        prec = getattr(mx, dtype)
        model = Net("bge", dtype=prec)
        head = Head(tag, dtype=prec)
        q = encode(model, head, queries, "query", batch=24)
        d = encode(model, head, texts, "doc", batch=24)
        similarities = []
        mismatch = 0
        for data, side, indices in [(q, "query", rows), (d, "doc", docs)]:
            with np.load(HOME / f"{split}_{side}.npz") as f:
                ptr = f["ptr"]
                token = f["ids"]
                spans = f["slots"]
                pooled = f["pooled"][indices].astype("f")
                norm = np.linalg.norm(pooled, axis=1)
                similarities.append(float(np.min(np.sum(data.pooled * pooled, axis=1) / norm)))
            for j, i in enumerate(indices):
                mismatch += int(not np.array_equal(data.ids(j), token[ptr[i] : ptr[i + 1]]))
                assert np.array_equal(
                    data.spans[data.ptr[j] : data.ptr[j + 1]], spans[ptr[i] : ptr[i + 1]]
                )
        assert mismatch == 0
        q.code = q.code.astype(prec)
        q.ref = q.ref.astype("f" if dtype == "float32" else "f2")
        for bits in (16, 8):
            file = CACHE / f"parity-{device}-{split}-{bits}.npz"
            save(d, file, bits=bits)
            book = restore(file)
            book.code = book.code.astype(prec)
            raw, forecast = predict(head, q, book, local, batch=64, full=True)
            errors = np.abs(np.concatenate(forecast) - np.concatenate(expected))
            changes = (raw[:, :, :2] != actual[:, :, :2]).any(2)
            result = dict(
                device=device,
                split=split,
                requests=n,
                addressed=n * 8,
                dtype=dtype,
                bits=bits,
                tokens=len(errors),
                ids_mismatch=mismatch,
                min_query_cosine=similarities[0],
                min_doc_cosine=similarities[1],
                mean_error=errors.mean(),
                p99_error=np.quantile(errors, 0.99),
                max_error=errors.max(),
                changed_span=int(changes.sum()),
                max_evidence=np.max(np.abs(raw[:, :, 2] - known)),
                top1_changes=int(((prior + 2 * raw[:, :, 2]).argmax(1) != gold).sum()),
                elapsed=time.perf_counter() - begin,
            )
            results.append(result)
            print(result, flush=True)
    write(f"lens_parity_{device}", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="gpu", choices=["cpu", "gpu"])
    p.add_argument("--split", default="tune")
    p.add_argument("--n", type=int, default=128)
    a = p.parse_args()
    verify(a.split, a.n, device=a.device)

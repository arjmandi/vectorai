"""Blockwise references across all paragraphs in each complete edition. CPU only."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from .hop_encode import array, encode
from .literary_bert import CACHE, RESULTS, Encoder

HOME = CACHE / "hop" / "volumes"


def multivector(net, x):
    s = time.perf_counter()
    q = net.encode_query(x["questions"], batch_size=32, show_progress_bar=False)
    read = time.perf_counter() - s
    lengths = np.array(list(map(len, q)))
    assert (lengths == 32).all()
    query = np.vstack([array(z) for z in q]).astype("f")
    tokens = np.empty((len(q), len(x["docs"]), 32), "f2")
    scores = np.empty(tokens.shape[:2], "f")
    written = 0.0
    docsizes = []
    largest = 0.0
    for lo in range(0, len(x["docs"]), 768):
        t = time.perf_counter()
        d = net.encode_document(x["docs"][lo : lo + 768], batch_size=16, show_progress_bar=False)
        offsets = np.cumsum([0] + [len(z) for z in d])
        assert (np.diff(offsets) > 0).all()
        docsizes.extend(np.diff(offsets).tolist())
        matrix = np.vstack([array(z) for z in d]).astype("f")
        now = time.perf_counter()
        written += now - t
        result = np.empty((len(query), len(d)), "f")
        for i in range(0, len(query), 96):
            similarities = query[i : i + 96] @ matrix.T
            result[i : i + len(similarities)] = np.maximum.reduceat(
                similarities, offsets[:-1], axis=1
            )
        shape = slice(lo, lo + len(d))
        v = result.reshape(len(q), 32, len(d)).transpose(0, 2, 1)
        tokens[:, shape] = v
        scores[:, shape] = v.sum(-1)
        read += time.perf_counter() - now
        check = array(net.similarity(q[:3], d[:3]))
        largest = max(largest, float(abs(check - scores[:3, lo : lo + 3]).max()))
        assert largest < 0.0002, largest
    return dict(
        scores=scores,
        tokens=tokens,
        qlength=lengths,
        doclength=np.array(docsizes),
        write=written,
        query=read,
        work=sum(docsizes),
        error=largest,
    )


@torch.inference_mode()
def run(arm, indices):
    if arm == "bge":
        net = Encoder()
    elif arm == "colbert":
        from sentence_transformers import MultiVectorEncoder

        net = MultiVectorEncoder(str(CACHE / "colbert"), device="cpu", local_files_only=True)
    else:
        raise ValueError(arm)
    start = time.perf_counter()
    rows = []
    for j in indices:
        path = HOME / f"{arm}-{j}.npz"
        if not path.exists():
            x = json.loads((HOME / f"source-{j}.json").read_bytes())
            y = encode(net, x) if arm == "bge" else multivector(net, x)
            assert np.isfinite(y["scores"]).all()
            tmp = path.with_suffix(".temporary.npz")
            np.savez(tmp, **y)
            tmp.replace(path)
            del y
        with np.load(path) as a:
            n, m = a["scores"].shape
            stats = {
                k: a[k].item() for k in ("write", "query", "work", "truncated", "error") if k in a
            }
        rows.append(dict(book=j, n=n, docs=m, **stats))
        print(arm, j, n, m, round(time.perf_counter() - start, 1), flush=True)
        if len(indices) == 44:
            with (RESULTS / f"volume_{arm}.csv").open("w") as stream:
                out = csv.DictWriter(stream, fieldnames=rows[0])
                out.writeheader()
                out.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--n", type=int, default=44)
    p.add_argument("models", nargs="+", choices=["bge", "colbert"])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for arm in args.models:
        run(arm, list(range(args.n)))

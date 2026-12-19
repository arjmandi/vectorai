"""Fixed CPU retrieval comparators. No access to hop count, author keywords or targets."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from .literary_bert import CACHE, PREFIX, RESULTS, Encoder

HOME = CACHE / "hop"


def encode(net, x):
    start = time.perf_counter()
    d, nd = net.embed(x["docs"], 512, 16)
    mid = time.perf_counter()
    q, nq = net.embed([PREFIX + s for s in x["questions"]], 256, 32)
    raw, _ = net.embed(x["questions"], 256, 32)
    end = time.perf_counter()
    return dict(
        d=d,
        q=q,
        raw=raw,
        doclength=nd,
        qlength=nq,
        scores=q @ d.T,
        write=mid - start,
        query=end - mid,
        work=int(nd.sum()),
        truncated=int((nd == 512).sum()),
    )


def array(tensor):
    return tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)


def multivector(net, x):
    start = time.perf_counter()
    d = net.encode_document(x["docs"], batch_size=16, show_progress_bar=False)
    mid = time.perf_counter()
    q = net.encode_query(x["questions"], batch_size=32, show_progress_bar=False)
    # Group query lengths. This avoids padding masks in the direct max-over-doc-tokens operator.
    offsets = np.cumsum([0] + [len(w) for w in d])
    v = np.concatenate([array(t) for t in d], axis=0).astype("f")
    lengths = np.array(list(map(len, q)))
    out = np.zeros((len(q), len(d)), "f")
    saved = []
    for w in sorted(set(lengths)):
        rows = np.flatnonzero(lengths == w)
        matrix = np.vstack([array(q[i]) for i in rows]).astype("f")
        pieces = []
        for i in range(0, len(matrix), 64):
            block = matrix[i : i + 64] @ v.T
            pieces.append(np.maximum.reduceat(block, offsets[:-1], axis=1))
        z = np.vstack(pieces).reshape(len(rows), w, len(d))
        out[rows] = z.sum(1)
        saved.append((rows, z.transpose(0, 2, 1)))
    end = time.perf_counter()
    reference = array(net.similarity(q[:3], d[:3]))
    residual = np.abs(reference - out[:3, :3]).max()
    if not residual < 0.0002:
        print(reference, out[:3, :3], flush=True)
        raise ValueError(f"ColBERT reference mismatch {residual}")
    token = np.full((len(q), len(d), max(lengths)), np.nan, "f2")
    for pos, z in saved:
        token[pos, :, : z.shape[2]] = z
    return dict(
        scores=out,
        tokens=token,
        qlength=lengths,
        doclength=np.diff(offsets),
        write=mid - start,
        query=end - mid,
        work=offsets[-1],
        error=residual,
    )


@torch.inference_mode()
def run(arm, indices):
    start = time.perf_counter()
    if arm == "bge":
        net = Encoder()
    elif arm == "colbert":
        from sentence_transformers import MultiVectorEncoder

        net = MultiVectorEncoder(str(CACHE / "colbert"), device="cpu", local_files_only=True)
    else:
        raise ValueError(arm)
    records = []
    for j in indices:
        f = HOME / f"{arm}-{j}.npz"
        if not f.exists():
            source = json.loads((HOME / f"source-{j}.json").read_bytes())
            answer = encode(net, source) if arm == "bge" else multivector(net, source)
            assert np.isfinite(answer["scores"]).all()
            tmp = f.with_suffix(".temporary.npz")
            np.savez(tmp, **answer)
            tmp.replace(f)
        with np.load(f) as a:
            n, m = a["scores"].shape
            stats = {
                k: a[k].item() for k in ("write", "query", "work", "truncated", "error") if k in a
            }
        records.append(dict(book=j, n=n, docs=m, **stats))
        print(arm, j, n, m, round(time.perf_counter() - start, 1), flush=True)
    if len(indices) == 44:
        with (RESULTS / f"hop_{arm}.csv").open("w") as stream:
            out = csv.DictWriter(stream, fieldnames=records[0])
            out.writeheader()
            out.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--n", type=int, default=44)
    p.add_argument("models", nargs="+", choices=["bge", "colbert"])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for arm in args.models:
        run(arm, list(range(args.n)))

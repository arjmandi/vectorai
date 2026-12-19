"""Measure all 12 heads as a single vector response. Exclude query encoding from every route."""

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

from src.attention_flow import lookup
from src.response import Response

from .common import BOOKS, OUT, read, token, write
from .distill import err, median, tensor


def dims(x):
    return tensor(x).reshape(len(x), 12, 32).transpose(0, 1).contiguous()[None]


def head(q, k, v, mask=None):
    out = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out[0].transpose(0, 1).reshape(-1, 384).numpy()


def main():
    torch.set_num_threads(4)
    lookup(33, True)
    result = []
    for b in BOOKS:
        total = sum(
            float(row[key])
            for key in ["partition_s", "labels_s", "fit_s"]
            for row in read("all_heads")
            if row["query"] == "novel" and row["book"] == b
        )
        q, k, v = [np.asarray(token(b, f), "f") for f in ("q", "k", "v")]
        fullk, fullv = dims(k), dims(v)
        with np.load(OUT / f"{b}-responses.npz") as data:
            ck, cv = tensor(data["keys"])[None], tensor(data["values"])[None]
            mask = tensor(data["counts"]).log()[None, :, None, :]
        reader = Response(b)
        for size in (1, 16, 256):
            sample = q[np.random.default_rng(550).choice(len(q), size, replace=False)]
            batch = dims(sample)
            ref, base = median(lambda batch=batch, K=fullk, V=fullv: head(batch, K, V), 13)
            direct, small = median(lambda batch=batch, K=ck, V=cv, m=mask: head(batch, K, V, m), 31)
            pred, field = median(lambda reader=reader, sample=sample: reader(sample), 21)
            ident, dense = median(
                lambda reader=reader, sample=sample: reader(sample, method="softmax"), 21
            )
            assert abs(direct - ident).max() < 2e-5
            for key, ms, out in [
                ("reference", base, ref),
                ("sdpa", small, direct),
                ("ddim", field, pred),
                ("numpy", dense, ident),
            ]:
                result.append(
                    dict(
                        book=b,
                        batch=size,
                        model=key,
                        ms=ms,
                        speedup=base / ms,
                        relative=err(out, ref),
                        build_s=0.0 if key == "reference" else total,
                        equal_work_batches=(total * 1000 / (base - ms)) if base > ms else "",
                    )
                )
            print(b, size, base, small, field, dense, flush=True)
            write("end_to_end", result)


if __name__ == "__main__":
    main()

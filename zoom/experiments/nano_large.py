"""Matched large reranker on the very same purchase menu as the small reader."""

from time import perf_counter as clock

import numpy as np
import torch

from src.data import CACHE

from .common import write
from .nano_data import DOMAINS, load
from .nano_rank import save
from .nano_review import path
from .race_data import encode, tokenizer
from .race_model import predict


def large():
    from sentence_transformers import CrossEncoder

    assert (CACHE / "ettin400/tokenizer.json").read_bytes() == (
        CACHE / "ettin/tokenizer.json"
    ).read_bytes()
    m = CrossEncoder(str(CACHE / "ettin400"), device="cpu", local_files_only=True)
    m.max_seq_length = 384
    assert m[0].model.config.pad_token_id == 50283
    return m.eval()


def process(b, net, t, opening):
    dest = path(b.name, "large")
    with np.load(save(b.name)) as f:
        ids = f["static"][:, :32].copy()
    if not dest.exists():
        a = clock()
        pairs = [(s, b.corpus[j]) for s, row in zip(b.questions, ids, strict=True) for j in row]
        tokens = encode(t, pairs)
        h = clock()
        logits = predict(net, tokens).reshape(ids.shape)
        r = clock()
        lengths = np.array(list(map(len, tokens)), "i")
        sample = np.linspace(0, len(pairs) - 1, 12, dtype=int)
        independent = net.predict([pairs[j] for j in sample], show_progress_bar=False)
        error = float(abs(independent - logits.ravel()[sample]).max())
        assert error < 1e-4, error
        z = np.sort(lengths)
        padded = sum(len(z[j : j + 16]) * z[j : j + 16].max() for j in range(0, len(z), 16))
        temp = dest.with_suffix(".temporary.npz")
        np.savez(
            temp,
            ids=ids,
            logits=logits,
            lengths=lengths.reshape(ids.shape),
            opening=opening,
            encode=h - a,
            forward=r - h,
            error=error,
            padded=padded,
        )
        temp.replace(dest)
    with np.load(dest) as f, np.load(path(b.name, "static")) as prior:
        np.testing.assert_array_equal(f["ids"], ids)
        np.testing.assert_array_equal(prior["ids"], ids)
        np.testing.assert_array_equal(prior["lengths"], f["lengths"])
        return dict(
            task=b.name,
            model="large",
            pairs=ids.size,
            n=len(ids),
            tokens=int(f["lengths"].sum()),
            capped=int((f["lengths"] == 384).sum()),
            **{k: f[k].item() for k in ("opening", "encode", "forward", "error", "padded")},
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    a = clock()
    t = tokenizer()
    m = large()
    opening = clock() - a
    rows = []
    for task in DOMAINS:
        print("starting", task, flush=True)
        row = process(load(task), m, t, opening)
        rows.append(row)
        write("nano_large", rows)
        print(task, round(row["forward"], 2), round(row["error"], 7), flush=True)

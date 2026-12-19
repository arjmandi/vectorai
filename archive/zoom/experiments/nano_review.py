"""Reference reranking without label access. Execute separate full passes for each initial ranking."""

from time import perf_counter as clock

import numpy as np
import torch

from .common import write
from .nano_data import DOMAINS, HOME, load
from .nano_rank import save
from .race_data import encode, tokenizer
from .race_model import model, predict

READERS = ("static", "static_pairs", "hybrid")
WIDTHS = (4, 8, 16, 32)


def path(task, key):
    return HOME / (task + "-review-" + key + ".npz")


def evaluate(b, key, net, t, opening):
    dest = path(b.name, key)
    with np.load(save(b.name)) as f:
        ids = f[key][:, : max(WIDTHS)].copy()
    if not dest.exists():
        a = clock()
        pairs = [(s, b.corpus[j]) for s, row in zip(b.questions, ids, strict=True) for j in row]
        tokens = encode(t, pairs)
        h = clock()
        logits = predict(net, tokens).reshape(ids.shape)
        r = clock()
        lengths = np.array(list(map(len, tokens)), "i")
        # Compare an independent padded batch from each full forward pass.
        iz = np.linspace(0, len(pairs) - 1, 12, dtype=int)
        sample = net.predict([pairs[j] for j in iz], show_progress_bar=False)
        error = float(abs(sample - logits.ravel()[iz]).max())
        assert error < 1e-4, error
        pad = np.sort(lengths)
        padded = sum(len(pad[j : j + 16]) * pad[j : j + 16].max() for j in range(0, len(pad), 16))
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
    with np.load(dest) as f:
        assert np.array_equal(f["ids"], ids)
        return dict(
            task=b.name,
            model=key,
            pairs=ids.size,
            n=len(ids),
            tokens=int(f["lengths"].sum()),
            capped=int((f["lengths"] == 384).sum()),
            **{k: f[k].item() for k in ("opening", "encode", "forward", "error", "padded")},
        )


def run():
    torch.set_num_threads(2)
    a = clock()
    t = tokenizer()
    net = model()
    net.max_seq_length = 384
    opening = clock() - a
    rows = []
    for i, task in enumerate(DOMAINS):
        b = load(task)
        j = i % len(READERS)
        for key in READERS[j:] + READERS[:j]:
            row = evaluate(b, key, net, t, opening)
            rows.append(row)
            write("nano_review", rows)
            print(task, key, round(row["forward"], 2), round(row["error"], 7), flush=True)


if __name__ == "__main__":
    run()

"""Independent score passes on titles or full posts. No label access."""

import sys
from time import perf_counter as clock

import numpy as np
import torch

from .common import write
from .forum_index import ORDER, load, path
from .race_data import encode, tokenizer
from .race_model import model, predict

VIEWS = (("full", "title"), ("full", "full"), ("title", "title"), ("title", "full"))


def route(task, proposal, view):
    return path(task, view, "cross-" + proposal)


def point(b, proposal, view, t, net, opening):
    dest = route(b.task, proposal, view)
    with np.load(path(b.task, proposal)) as f:
        ids = f["static"][:, :32]
    if not dest.exists():
        a = clock()
        corpus = getattr(b, view)
        z = np.empty(ids.shape, "f")
        lengths = np.empty(ids.shape, "i")
        padded = 0
        prep = 0.0
        elapsed = 0.0
        for start in range(0, len(ids), 64):
            rows = slice(start, start + 64)
            x = clock()
            pairs = [
                (q, corpus[j])
                for q, row in zip(b.questions[rows], ids[rows], strict=True)
                for j in row
            ]
            tokens = encode(t, pairs)
            u = clock()
            z[rows] = predict(net, tokens).reshape(ids[rows].shape)
            h = clock()
            prep += u - x
            elapsed += h - u
            sizes = np.array(list(map(len, tokens)))
            lengths[rows] = sizes.reshape(ids[rows].shape)
            sizes.sort()
            padded += sum(
                len(sizes[j : j + 16]) * sizes[j : j + 16].max() for j in range(0, len(sizes), 16)
            )
            if start % 256 == 0:
                print(b.task, proposal, view, start, round(clock() - a, 2), flush=True)
        total = clock() - a
        idx = np.linspace(0, ids.size - 1, 24, dtype=int)
        pairs = [(b.questions[j // 32], corpus[ids.ravel()[j]]) for j in idx]
        ref = net.predict(pairs, show_progress_bar=False)
        error = float(abs(ref - z.ravel()[idx]).max())
        assert error <= 1.0e-4
        temp = dest.with_suffix(".temporary.npz")
        np.savez(
            temp,
            ids=ids,
            logits=z,
            lengths=lengths,
            padded=padded,
            opening=opening,
            total=total,
            encode=prep,
            forward=elapsed,
            error=error,
        )
        temp.replace(dest)
    with np.load(dest) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        return dict(
            task=b.task,
            proposal=proposal,
            view=view,
            n=len(ids),
            pairs=ids.size,
            tokens=f["lengths"].sum(),
            capped=(f["lengths"] == 384).sum(),
            **{
                k: f[k].item() for k in ("padded", "opening", "total", "encode", "forward", "error")
            },
        )


def execute(stage):
    torch.set_num_threads(2)
    a = clock()
    t = tokenizer()
    net = model()
    net.max_seq_length = 384
    opening = clock() - a
    rows = []
    for name in ORDER:
        b = load(name)
        for proposal, view in VIEWS[2 * stage : 2 * stage + 2]:
            r = point(b, proposal, view, t, net, opening)
            print(name, proposal, view, round(r["forward"], 2), round(r["error"], 7), flush=True)
            rows.append(r)
            write("forum_review_" + ("full", "title")[stage], rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("full", "title")
        execute(("full", "title").index(job))

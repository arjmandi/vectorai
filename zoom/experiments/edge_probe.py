"""Reproduce the external development count targets, without reading test data."""

import sys
from time import perf_counter

import numpy as np
import torch

from src.edge_data import DIR, Article, gold, items, seen, training_facts, triples
from src.edge_reader import Packing, Reader, pack

from .common import write


def measure(n, keys):
    torch.set_num_threads(1)
    raw = items("dev")[:n]
    docs = [Article.from_record(q) for q in raw]
    labels = [gold(q) for q in raw]
    truth = sum(map(len, labels))
    others = training_facts() if n == 500 else None
    reader = Reader()
    output = []
    for key in keys:
        tokens = key.split(".")
        style = Packing(*tokens[:3], repeat="each" in tokens)
        eps = 1e-10 if "tiny" in tokens else 1e-5
        a, b, c = np.zeros((3, 3), int)
        margins = [reader.shift, 0, -reader.shift]
        missing = length = clipped = 0
        arrays = []
        start = perf_counter()
        for i, doc in enumerate(docs):
            block = pack(doc, style)
            length += len(block.tokens)
            missing += sum(not loc for loc in block.locations)
            clipped += int(block.before_clip > 512)
            z = reader(block, eps).numpy()
            if n == 500:
                arrays.append(z)
            for j, margin in enumerate(margins):
                pred = triples(len(doc.entities), z, margin)
                ok = pred & labels[i]
                a[j] += len(pred)
                b[j] += len(ok)
                if others is not None:
                    c[j] += sum(seen(doc, h, r, t, others) for h, r, t in ok)
            if (i + 1) % 100 == 0 or i in (0, 9):
                print("probe", key, i + 1, round(perf_counter() - start, 2), flush=True)
        for j, margin in enumerate(margins):
            f1 = 2 * b[j] / (a[j] + truth)
            distance = abs(a[j] - 14925) + abs(b[j] - 12528) + abs(c[j] - 1832) if n == 500 else ""
            output.append(
                dict(
                    panel="dev",
                    n=n,
                    style=style.label,
                    epsilon=eps,
                    cutoff=margin,
                    words=length,
                    missing=missing,
                    clipped=clipped,
                    reference=truth,
                    emitted=a[j],
                    right=b[j],
                    seen=c[j] if others is not None else "",
                    distance=distance,
                    f1=f1,
                    seconds=perf_counter() - start,
                )
            )
            print(key, margin, a[j], b[j], round(100 * f1, 3), distance, flush=True)
        if arrays:
            path = DIR / ("dev_" + key + ".npz")
            np.savez(
                path,
                ptr=np.cumsum([0] + [len(x) for x in arrays], dtype=np.int64),
                scores=np.concatenate(arrays),
            )
    tag = "_".join(keys).replace(".", "-")
    write(f"edge_dev_{n}_{tag}", output)


if __name__ == "__main__":
    measure(int(sys.argv[1]), sys.argv[2:])

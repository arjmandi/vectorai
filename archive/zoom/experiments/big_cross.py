"""Larger contemporary neural reranker. Reuse an identical candidate set."""

import sys
import time

import numpy as np

from src.data import CACHE
from src.net import Net

from .common import write
from .evidence_data import papers
from .evidence_study import base, gather, metrics, panel, top


def run(split, network):
    p = panel(split)
    pairs = []
    for d in papers(split):
        for j, q in enumerate(d.requests):
            if d.gold[j]:
                pairs.append((q, d.docs))
    width = 32 if split == "novels" else 12
    b = base(p, {"colbert": 1})
    order = top(b, width)
    ids = np.column_stack(np.where(gather(p["ok"], order)))
    inputs = [(pairs[i][0], pairs[i][1][order[i, k]]) for i, k in ids]
    dst = CACHE / f"big-{split}.npz"
    vals = []
    start = time.perf_counter()
    if dst.exists():
        t = np.load(dst)
        assert np.array_equal(order, t["order"])
        vals.extend(t["score"].tolist())
    for lo in range(len(vals), len(inputs), 512):
        vals.extend(network.batch(inputs[lo : lo + 512], n=12, limit=384).tolist())
        np.savez(dst, order=order, score=vals)
        if lo % 2048 == 0:
            print(split, len(vals), len(inputs), round(time.perf_counter() - start, 1), flush=True)
    s = np.full(order.shape, -1e6)
    s[tuple(ids.T)] = vals
    rows = []
    for k in [3, 6, 12, width]:
        if k == width == 12 and len(rows) > 6:
            break
        for tag, score in [
            ("colbert", gather(b, order)),
            ("small", gather(np.where(p["ok"], p["cross"], -1e6), order)),
            ("big", s),
        ]:
            idx = gather(order, top(score[:, :k]))
            v = metrics(p, idx)
            rows.append(
                dict(
                    split=split,
                    method=tag,
                    first_k=k,
                    n=len(idx),
                    avg_passages=np.minimum(k, p["size"]).mean(),
                    **{key: x.mean() for key, x in v.items()},
                )
            )
    write(f"big_{split}", rows)
    print(rows[-1], flush=True)


if __name__ == "__main__":
    m = Net("ettin400")
    for split in sys.argv[1:]:
        run(split, m)

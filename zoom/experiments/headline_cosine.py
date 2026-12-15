"""Independent cosine checks for the visible-title experiment."""

import json
import time

import numpy as np
import torch

from .article_cosine import CACHE, Independent, save


def run():
    data = json.loads((CACHE / "accounts" / "headline_test_texts.json").read_bytes())
    net = Independent()
    words = {}

    def key(t):
        return words.setdefault(t, len(words))

    ids = np.array([[key(v) for v in x] for x in data["target"]])
    answers = np.array([[[key(v) for v in pair] for pair in record] for record in data["output"]])
    order = list(words)
    t0 = time.perf_counter()
    parts = []
    for i in range(0, len(words), 512):
        a, _ = net.embed(order[i : i + 512])
        parts.append(a)
        print(i, len(words), round(time.perf_counter() - t0, 1), flush=True)
    matrix = np.vstack(parts)
    if "" in words:
        matrix[words[""]] = 0
    valid = np.array([[bool(v) for v in x] for x in data["target"]])
    matches = (matrix[ids][:, None] * matrix[answers]).sum(-1)
    n = len(valid)
    weights = np.random.default_rng(9071).multinomial(n, np.full(n, 1.0 / n), size=5000).astype("d")
    results = []
    diffs = []
    arms = data["arms"]
    for level in ("tiny", "short", "all", "paired"):
        if level == "all":
            point = np.mean([matches[valid[:, j], :, j].mean(0) for j in range(2)], 0)
            total = (weights @ (matches * valid[:, None]).reshape(n, -1)).reshape(
                5000, len(arms), 2
            )
            dist = (total / (weights @ valid)[:, None]).mean(2)
            count = n
        else:
            if level == "paired":
                use = valid.all(1)
                val = matches.mean(2)
            else:
                j = int(level == "short")
                use = valid[:, j]
                val = matches[:, :, j]
            count = use.sum()
            point = val[use].mean(0)
            dist = (weights[:, use] @ val[use]) / weights[:, use].sum(1)[:, None]
        for j, k in enumerate(arms):
            results.append(dict(method=k, level=level, n=count, cosine=point[j]))
            for ref in (
                "pinned",
                "history",
                "fresh",
                "conditional_50",
                "free_direct",
                "free_graph",
            ):
                if ref == k:
                    continue
                i = arms.index(ref)
                lo, hi = np.quantile(dist[:, i] - dist[:, j], [0.025, 0.975])
                diffs.append(
                    dict(
                        method=ref,
                        ref=k,
                        level=level,
                        n=count,
                        delta=point[i] - point[j],
                        lo=lo,
                        hi=hi,
                    )
                )
    save("headline_test_independent", results)
    save("headline_test_independent_diff", diffs)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()

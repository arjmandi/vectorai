"""Independent MiniLM similarity check. Raw text remains under tmp."""

import argparse
import json
import time

import numpy as np
import torch

from .article_cosine import CACHE, Independent, save


def evaluate(tag):
    data = json.loads((CACHE / "accounts" / (tag + "_texts.json")).read_bytes())
    net = Independent()
    words = {}

    def index(t):
        return words.setdefault(t, len(words))

    def keys(x):
        return [index(t) for t in x]

    ids = np.array(list(map(keys, data["target"])))
    answers = np.array([list(map(keys, record)) for record in data["output"]])
    ordered = list(words)
    start = time.perf_counter()
    parts = []
    chunks = 0
    for i in range(0, len(words), 512):
        vectors, extra = net.embed(ordered[i : i + 512])
        parts.append(vectors)
        chunks += extra
        print(tag, i, len(words), chunks, round(time.perf_counter() - start, 1), flush=True)
    table = np.vstack(parts)
    if "" in words:
        table[words[""]] = 0
    valid = np.array([list(map(bool, y)) for y in data["target"]])
    matches = np.einsum("ndk,nadk->nad", table[ids], table[answers], dtype="d")
    n = len(valid)
    weights = np.random.default_rng(9071).multinomial(n, np.full(n, 1.0 / n), size=5000).astype("d")
    totals = []
    comparisons = []
    arms = data["arms"]
    boot = []
    mean = []
    for level in ("tiny", "short", "equal", "paired"):
        if level == "equal":
            score = (mean[0] + mean[1]) / 2
            draw = (boot[0] + boot[1]) / 2
            count = n
        else:
            if level == "paired":
                select = valid.all(1)
                m = matches.mean(2)
            else:
                j = int(level == "short")
                select = valid[:, j]
                m = matches[:, :, j]
            count = select.sum()
            score = m[select].mean(0)
            draw = (weights[:, select] @ m[select]) / weights[:, select].sum(1)[:, None]
            boot.append(draw)
            mean.append(score)
        for j, k in enumerate(arms):
            totals.append(dict(method=k, level=level, n=count, cosine=score[j]))
            for i, base in enumerate(arms):
                if i == j:
                    continue
                lo, hi = np.quantile(draw[:, j] - draw[:, i], [0.025, 0.975])
                comparisons.append(
                    dict(
                        method=k,
                        base=base,
                        level=level,
                        n=count,
                        difference=score[j] - score[i],
                        low=lo,
                        high=hi,
                    )
                )
    save(tag + "_independent", totals)
    save(tag + "_independent_diff", comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for name in a.names:
        evaluate(name)

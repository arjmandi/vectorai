"""Hold a separate text similarity model out of all fitting and all choices."""

import argparse
import json
import time

import numpy as np
import torch

from .article_cosine import CACHE, Independent, save


def run(name):
    t0 = time.perf_counter()
    data = json.loads((CACHE / "accounts" / (name + "_texts.json")).read_bytes())
    arms = data["arms"]
    ids = {}

    def index(s):
        return ids.setdefault(s, len(ids))

    keys = np.array([[index(s) for s in t] for t in data["target"]])
    hyps = np.array([[[index(s) for s in t] for t in y] for y in data["output"]])
    values = list(ids)
    net = Independent()
    vectors = []
    for j in range(0, len(ids), 512):
        v, _ = net.embed(values[j : j + 512])
        vectors.append(v)
        print(name, j, len(ids), round(time.perf_counter() - t0, 2), flush=True)
    z = np.concatenate(vectors)
    if "" in ids:
        z[ids[""]] = 0.0
    scores = (z[keys][:, None, :, :] * z[hyps]).sum(3)
    valid = np.array([[bool(s) for s in t] for t in data["target"]])
    n = len(valid)
    rng = np.random.default_rng(9071)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=3000).astype("d")
    table = []
    changes = []
    for level in ["tiny", "short", "paired", "all"]:
        if level == "all":
            point = np.stack([scores[valid[:, j], :, j].mean(0) for j in range(2)]).mean(0)
            total = (weights @ (scores * valid[:, None]).reshape(n, -1)).reshape(3000, len(arms), 2)
            dist = (total / (weights @ valid)[:, None]).mean(2)
            count = n
        else:
            if level == "paired":
                use = valid.all(1)
                val = scores.mean(2)
            else:
                j = int(level == "short")
                use = valid[:, j]
                val = scores[:, :, j]
            count = use.sum()
            point = val[use].mean(0)
            dist = (weights[:, use] @ val[use]) / weights[:, use].sum(1)[:, None]
        for j, k in enumerate(arms):
            table.append(dict(method=k, level=level, n=count, cosine=point[j]))
            for ref in ["joint", "rank", *arms[12:]]:
                if ref == k:
                    continue
                i = arms.index(ref)
                lo, hi = np.quantile(dist[:, i] - dist[:, j], [0.025, 0.975])
                changes.append(
                    dict(
                        method=ref, control=k, level=level, delta=point[i] - point[j], lo=lo, hi=hi
                    )
                )
    save(name + "_independent", table)
    save(name + "_independent_diff", changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="accounts")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(a.name)

"""Secondary frozen similarity on overview texts and labels. Same encoder both directions."""

import sys
import time

import numpy as np
import orjson

from src.data import CACHE, RESULTS, key
from src.net import Net
from src.overview import render

from .common import bootstrap, write
from .scidata import load


def compare(split="test", file="inc", model="bge"):
    data = load(split)
    root = file + "_" + split
    paths = orjson.loads((RESULTS / (root + "_paths.json")).read_bytes())
    allow = {
        "increment",
        "same_separate",
        "same_initial",
        "cap_fit_mmr",
        "fit_mmr",
        "term_flow",
        "lexrank",
        "lead",
    }
    if file != "inc":
        allow = {r["method"] for r in paths}
    texts = {}

    def index(t):
        return texts.setdefault(t, len(texts))

    reference = np.array([[index(s) for s in r["targets"]] for r in data])
    ids = {m: [] for m in sorted(allow)}
    for r in paths:
        if r["method"] not in allow:
            continue
        p = data[r["index"]]
        assert r["id"] == p["id"] and len(ids[r["method"]]) == r["index"]
        ids[r["method"]].append([index(t) for t in render(p["sentences"], r["path"])])
    begin = time.perf_counter()
    cache = CACHE / f"{root}-{model}-sentences.npz"
    fingerprint = key(str(list(texts)))
    if not cache.exists() or np.load(cache)["digest"].item() != fingerprint:
        net = Net(model)
        mats = []
        trunc = 0
        alltexts = list(texts)
        for i in range(0, len(alltexts), 512):
            batch = alltexts[i : i + 512]
            mats.append(net.embed(batch, limit=512, batch=16))
            trunc += sum(bool(t.overflowing) for t in net.t.encode_batch(batch))
            print(root, i, len(texts), trunc, round(time.perf_counter() - begin, 3), flush=True)
        np.savez(cache, digest=fingerprint, mat=np.concatenate(mats), trunc=trunc)
    z = np.load(cache)
    mat = z["mat"]
    scores = {name: (mat[reference] * mat[pos]).sum(2) for name, pos in ids.items()}
    tags = np.array([p["source"] for p in data])
    primary = "increment" if file == "inc" else "joint"
    rows = []
    for group in ["all", *np.unique(tags)]:
        use = np.flatnonzero(tags == group) if group != "all" else np.arange(len(data))
        for name, value in scores.items():
            a, lower_ci, u = bootstrap((scores[primary][use] - value[use]).mean(1), use)
            rows.append(
                dict(
                    group=group,
                    method=name,
                    n=len(use),
                    overall=value[use].mean(),
                    short=value[use, 0].mean(),
                    medium=value[use, 1].mean(),
                    long=value[use, 2].mean(),
                    delta=a,
                    lo=lower_ci,
                    hi=u,
                    total_strings=len(mat),
                    truncated=int(z["trunc"]),
                )
            )
    write(root + "_cosine", rows)


if __name__ == "__main__":
    compare(*sys.argv[1:])

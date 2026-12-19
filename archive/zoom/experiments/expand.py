"""When and why widening an evidence search helps, without free verifier observations."""

import json
import sys
import time

import numpy as np

from src.data import CACHE, OUT, RESULTS, squad
from src.flow import penalty
from src.read import END, START, SpanReader

from .candidates import get
from .common import bootstrap, score, write


def policies():
    cfg = json.loads((OUT / "bounded.json").read_text())
    return {
        "balanced": dict(scale=1.5, center=14.0, null=0.5, limit=1.0e6),
        "two-1.7": cfg["two-1.7"],
        "two-1.5": cfg["two-1.5"],
    }


def prefix(b, o, cfg):
    known = np.isfinite(o[:, :, 0])
    count = known.sum(1)
    assert np.all(known == (np.arange(o.shape[1])[None, :] < count[:, None]))
    ll = np.maximum(
        -cfg["limit"],
        penalty(np.where(known[:, :, None], o, 0.0), cfg["scale"], cfg["center"], cfg["null"]),
    )
    z = np.where(known, b + ll, -np.inf)
    winner = z.argmax(1)
    stopped = np.maximum.accumulate(z, axis=1)[:, :-1] >= b[:, 1:]
    needed = 1 + (~stopped).sum(1)
    return winner, np.minimum(needed, count), needed > count


def expand(d, split, ids, b):
    dest = CACHE / f"{split}-wide.npz"
    if dest.exists():
        z = np.load(dest)
        assert np.array_equal(ids, z["ids"])
        return z["obs"]
    n, m = ids.shape
    obs = np.full((n, m, 8), np.nan, dtype="f")
    obs[:, :8] = get(split, "reader", np.arange(n), ids[:, :8])
    net = SpanReader()
    start = time.perf_counter()
    for j in range(8, m):
        ask = np.logical_or.reduce([prefix(b, obs, c)[2] for c in policies().values()])
        ii = np.flatnonzero(ask)
        if not len(ii):
            break
        assert np.isfinite(obs[ii, j - 1, 0]).all()
        pairs = [(d.queries[i], d.docs[ids[i, j]]) for i in ii]
        out = np.concatenate([net(pairs[q : q + 768], 24) for q in range(0, len(ii), 768)])
        obs[ii, j] = out
        print(split, j + 1, len(ii), round(time.perf_counter() - start, 1), flush=True)
    np.savez(dest, obs=obs, ids=ids)
    return obs


def assess(split):
    d = squad(split)
    rank = np.load(CACHE / f"{split}-rank.npz")
    ids, b = rank["prior"], rank["b"]
    obs = expand(d, split, ids, b)
    i = np.arange(len(ids))
    rows = []
    effects = []
    traces = {}
    for tag, policy in policies().items():
        store = {}
        for k in [8, 12, 16, 24]:
            w, r, more = prefix(b[:, :k], obs[:, :k], policy)
            assert not more.any() and np.all(w < r)
            pred = ids[i, w]
            hit = pred == d.labels
            unlisted = (ids[:, :k] != d.labels[:, None]).all(1)
            exact = np.zeros(len(i))
            f1 = np.zeros(len(i))
            for j in i:
                a, c = obs[j, w[j], [START, END]].astype(int)
                exact[j], f1[j] = score(d.docs[pred[j]][a:c], d.refs[j])
            groups = [unlisted, ~unlisted & ~hit, hit & (exact == 0), hit & (exact == 1)]
            assert np.all(np.sum(groups, axis=0) == 1)
            rows.append(
                dict(
                    method=tag,
                    depth=k,
                    n=len(i),
                    reads=r.mean(),
                    beyond=int(np.sum(r > 8)),
                    p95=np.quantile(r, 0.95),
                    hit=hit.mean(),
                    f1=f1.mean(),
                    em=exact.mean(),
                    grounded=(hit * f1).mean(),
                    absent=int(groups[0].sum()),
                    ranking=int(groups[1].sum()),
                    span=int(groups[2].sum()),
                    correct=int(groups[3].sum()),
                )
            )
            store[k] = np.column_stack([r, hit, f1, exact, hit * f1])
            traces[tag + "_" + str(k)] = np.column_stack([store[k], w])
        for k in [12, 16, 24]:
            for j, label in enumerate(["reads", "hit", "f1", "em", "grounded"]):
                a = store[k][:, j]
                x = store[8][:, j]
                v, lo, hi = bootstrap(a - x, d.cluster, n=2500)
                effects.append(
                    dict(
                        method=tag,
                        depth=k,
                        metric=label,
                        delta=v,
                        lo=lo,
                        hi=hi,
                        wins=int(np.sum(a > x)),
                        losses=int(np.sum(a < x)),
                    )
                )
    write("expand_" + split, rows)
    write("expand_" + split + "_paired", effects)
    np.savez_compressed(RESULTS / f"expand_{split}.npz", **traces)
    for r in rows:
        if r["depth"] in [8, 24]:
            print(split, r, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        assess(s)

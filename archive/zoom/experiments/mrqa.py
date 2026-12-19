"""Fresh article collections. Use the same frozen policies without any adaptation."""

import gzip
import json
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import orjson
from catboost import CatBoostClassifier

from src.confidence import decisions, resolve, scores
from src.data import CACHE, OUT
from src.flow import penalty, replay
from src.index import BM, features, pack, sorted_prior, terms, unpack
from src.read import END, START, TRUNC, SpanReader

from .bounded import policies
from .common import bootstrap, score, write


def windows(text, size=224, stride=160):
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    for i in range(0, len(spans), stride):
        end = min(len(spans), i + size)
        yield spans[i][0], spans[end - 1][1]
        if end == len(spans):
            break


def data(split):
    with gzip.open(CACHE / f"{split}.jsonl.gz") as f:
        orjson.loads(next(f))
        raw = [orjson.loads(line) for line in f]
    docs = []
    contexts = {}
    queries = {}
    records = 0
    for p in raw:
        txt = p["context"]
        if txt not in contexts:
            bounds = []
            for a, b in windows(txt):
                bounds.append((len(docs), a, b))
                docs.append(txt[a:b])
            contexts[txt] = len(contexts), bounds
        group, regions = contexts[txt]
        for q in p["qas"]:
            records += 1
            g, refs, marked = queries.setdefault(q["question"].strip(), (group, set(), set()))
            refs.update(q["answers"])
            for resp in q["detected_answers"]:
                for lo, hi in resp["char_spans"]:
                    marked.update(i for i, s, e in regions if s <= lo and hi < e)
    return SimpleNamespace(
        docs=docs,
        qs=list(queries),
        records=records,
        group=np.array([v[0] for v in queries.values()]),
        refs=[sorted(v[1]) for v in queries.values()],
        targets=[v[2] for v in queries.values()],
        contexts=len(contexts),
    )


def read(d, split):
    filename = CACHE / f"mrqa-{split}.npz"
    if filename.exists():
        a = np.load(filename)
        return a["ids"], a["prior"], a["obs"]
    model = CatBoostClassifier().load_model(str(OUT / "prior.cbm"))
    shortlist = CACHE / f"mrqa-{split}-prior.npz"
    if not shortlist.exists():
        from src.net import Net

        e = Net("bge")
        db = unpack(pack(e.embed(d.docs, batch=24)))
        q = e.embed(d.qs, query=True, batch=64)
        bm = BM(d.docs)
        ids = []
        b = []
        for i in range(0, len(q), 256):
            qq = d.qs[i : i + 256]
            idx, f = features(
                q[i : i + 256] @ db.T,
                bm.score(qq),
                bm.length,
                np.array([len(terms(s)) for s in qq]),
            )
            order, prior = sorted_prior(model, f)
            ids.append(np.take_along_axis(idx, order[:, :8], axis=1))
            b.append(prior[:, :8])
        np.savez(shortlist, ids=np.concatenate(ids), b=np.concatenate(b))
        del e, db, q
    items = np.load(shortlist)
    ids, b = items["ids"], items["b"]
    print(split, "shortlist", ids.shape, flush=True)
    net = SpanReader()
    cache = CACHE / f"mrqa-{split}-partial.npy"
    obs = [np.load(cache)] if cache.exists() else []
    t = time.perf_counter()
    for lo in range(sum(len(x) for x in obs), len(d.qs), 128):
        pairs = [(d.qs[i], d.docs[j]) for i in range(lo, min(lo + 128, len(ids))) for j in ids[i]]
        obs.append(net(pairs, 24).reshape(-1, 8, 8))
        if lo % 512 == 0:
            print(split, lo, round(time.perf_counter() - t, 2), flush=True)
            np.save(cache, np.concatenate(obs))
    o = np.concatenate(obs)
    np.savez(filename, ids=ids, prior=b, obs=o)
    return ids, b, o


def run(split):
    d = data(split)
    print(split, len(d.docs), len(d.qs), flush=True)
    ids, p, o = read(d, split)
    em = np.zeros_like(p)
    f1 = np.zeros_like(p)
    hit = np.zeros_like(p)
    for i, j in np.ndindex(ids.shape):
        a, b = o[i, j, [START, END]].astype(int)
        pred = d.docs[ids[i, j]][a:b]
        em[i, j], f1[i, j] = score(pred, d.refs[i])
        hit[i, j] = int(ids[i, j] in d.targets[i])
    i = np.arange(len(ids))
    win = decisions(p, o)
    target = win[:, -1]
    rank = np.where(hit.max(1) > 0, hit.argmax(1), 8)
    late = (rank >= 4) & (rank < 8)
    modes = {f"fixed{k}": (win[:, k - 1], np.repeat(k, len(ids))) for k in range(1, 9)}
    for label, center in [("balanced", 14), ("fast", 12), ("quality", 16)]:
        modes[label] = replay(p, penalty(o, 1.5, center, 0.5))
    for label, params in json.loads((OUT / "bounded.json").read_text()).items():
        modes[label] = policies(SimpleNamespace(p=p, o=o, i=i), params)
    for label, threshold in json.loads((OUT / "cutoffs.json").read_text()).items():
        modes[label] = resolve(scores(p, o), win, threshold)
    rows = []
    ci = []
    for label, (w, n) in modes.items():
        one = hit[i, w]
        support = one * f1[i, w]
        stats = dict(
            dataset=split,
            method=label,
            n=len(i),
            raw=d.records,
            sources=d.contexts,
            windows=len(d.docs),
            unmapped=sum(not a for a in d.targets),
            hit8=(rank < 8).mean(),
            reads=n.mean(),
            em=em[i, w].mean(),
            f1=f1[i, w].mean(),
            hit=one.mean(),
            grounded=support.mean(),
            truncated=o[i, w, TRUNC].mean(),
            changed=(w != target).mean(),
            late_n=late.sum(),
            late_error=(w[late] != target[late]).mean(),
            late_hit=one[late].mean(),
            p95=np.quantile(n, 0.95),
        )
        rows.append(stats)
        for k, a in [("f1", f1), ("source", hit), ("support", hit * f1)]:
            v, lower_ci, u = bootstrap(a[i, w] - a[i, target], d.group, n=2500)
            ci.append(dict(dataset=split, method=label, metric=k, diff=v, lo=lower_ci, hi=u))
        if label in ["fixed8", "balanced", "two-1.7", "protect", "dual-1.5"]:
            print(
                split,
                label,
                *[round(stats[k], 4) for k in ["reads", "f1", "hit", "changed", "late_hit"]],
                flush=True,
            )
    write(f"shift_{split}", rows)
    write(f"shift_{split}_paired", ci)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)

"""Held-out chapter matching, same posting counts, simple controls and certified early exit."""

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import RESULTS
from src.landmarks import LIMITS, assignment, certify

from .address_data import Estimate
from .address_select import CONFIG, Questions, ranking, recipe
from .common import bootstrap, write
from .story_data import ids


def candidates():
    plans = json.loads(CONFIG.read_bytes())
    for name in ("own", "bm", "first", "rarity", "expected", "margin", "contrast", "positive"):
        plans["admit_" + name] = dict(plans["learned"], admit=name)
    plans.update(
        bm25=recipe("bm", "own", "term"),
        bm25_first=recipe("bm", "first", "term"),
        tfidf=recipe("tfidf", "own", "cosine", True),
        binary=recipe("inverse", "own", "binary"),
        word=recipe("count", "own", "term"),
        separation=recipe("separation", "margin"),
        signed=recipe("signed", "margin"),
    )
    return plans


def workload(z, bid, detailed=True):
    rows = []
    stop = []
    d = z.d
    at = np.array([len(x.split()) for x in z.prompts])

    def add(name, cap, y, entries, hits):
        top, mrr = ranking(y, z.correct)
        active = np.arange(len(top))
        col = np.bincount(z.correct)

        def mean(v):
            return np.bincount(z.correct[active], weights=np.asarray(v)[active]) / col

        cols = np.vstack([mean(top), mean(mrr), mean(hits), mean(at)])
        for k in range(z.n):
            rows.append(
                dict(
                    book=bid,
                    method=name,
                    cap=cap or 0,
                    chapter=k,
                    chapters=z.n,
                    n=col[k],
                    top=cols[0, k],
                    rr=cols[1, k],
                    operations=cols[2, k],
                    words=cols[3, k],
                    entries=entries / z.n,
                    fraction=entries / len(d.keys),
                )
            )

    for name, rule in candidates().items():
        coef, order = assignment(d, z.pred, rule)
        q = z.queries[rule["query"]]
        for cap, y in zip(LIMITS, z.run(rule, (coef, order)), strict=True):
            use = (order <= cap) if cap else np.ones(len(coef), bool)
            count = np.bincount(d.keys[use & (coef != 0)], minlength=len(d.index))
            hits = q.sign() @ count
            add(name, cap, y, int(use.sum()), hits)
        if name in ("bm25", "certificate", "separation"):
            start = time.perf_counter()
            early, when, seen = certify(q, d.records(coef), d.records(order), LIMITS)
            elapsed = time.perf_counter() - start
            early_top = ranking(early, z.correct)[0]
            direct_top = ranking(y, z.correct)[0]
            changed = np.any((y == y.max(1)[:, None]) != (early == early.max(1)[:, None]), axis=1)
            assert not changed.any() and np.array_equal(early_top, direct_top)
            assert np.all(seen <= hits)
            stop.append(
                dict(
                    book=bid,
                    method=name,
                    n=len(seen),
                    full=int(hits.sum()),
                    visited=int(seen.sum()),
                    unresolved=int((when == len(LIMITS) - 1).sum()),
                    changed=changed.sum(),
                    seconds=elapsed,
                    **{
                        "at_" + str(cap or 0): int((when == i).sum())
                        for i, cap in enumerate(LIMITS)
                    },
                )
            )
    mu = 850.0
    background = np.bincount(d.keys, d.count) / d.count.sum()
    terms = np.log1p(d.count / (mu * background[d.keys]))
    raw = z.q
    size = np.asarray(raw.sum(1))
    ll = (raw @ d.records(terms).T).toarray() - size * np.log1p(d.length / mu)
    add("likelihood", None, ll, len(d.keys), raw.sign() @ np.bincount(d.keys))
    if detailed:
        m = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32
        )
        chapters = m.fit_transform(z.texts)
        prompts = m.transform(z.prompts)
        y = (prompts @ chapters.T).toarray()
        hits = prompts.sign() @ np.bincount(chapters.indices, minlength=chapters.shape[1])
        add("characters", None, y, chapters.nnz, hits)
    return rows, stop


def report(rows, early, root):
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / (root + "_chapter.csv"), index=False)
    cols = ["n", "top", "rr", "operations", "words", "entries", "fraction"]
    means = raw.groupby(["book", "cap", "method"])[cols].mean().reset_index()
    allcuts = []
    diff = []
    for cap, d in [
        (-1, means[means.cap > 0].groupby(["book", "method"])[cols].mean().reset_index()),
        *list(means.groupby("cap")),
    ]:
        for tag, p in d.groupby("method"):
            allcuts.append(
                dict(cap=cap, method=tag, books=len(p), **{c: p[c].mean() for c in cols[1:]})
            )
        for main in ("learned", "brief", "certificate", "separation"):
            for name in ["top", "rr"]:
                x = d.pivot(index="book", columns="method", values=name)
                for col in x:
                    if col == main:
                        continue
                    a, m, b = bootstrap(x[main].to_numpy() - x[col].to_numpy(), x.index, 5000)
                    diff.append(
                        dict(cap=cap, method=main, baseline=col, metric=name, delta=a, lo=m, hi=b)
                    )
    write(root, allcuts)
    write(root + "_diff", diff)
    write(root + "_early", early)
    rev = []
    for tag in ("learned", "simple", "bm25", "tfidf", "full", "certificate"):
        a = raw[raw.method == tag].pivot(index=["book", "chapter"], columns="cap", values="top")
        for low, high in ((16, 64), (64, 144), (64, 256), (64, 0), (256, 0)):
            v = a[high] - a[low]
            rev.append(
                dict(
                    method=tag,
                    low=low,
                    high=high,
                    n=len(v),
                    gain=(v > 0).sum(),
                    loss=(v < 0).sum(),
                    flat=(v == 0).sum(),
                    change=v.groupby("book").mean().mean(),
                )
            )
    write(root + "_reversals", rev)
    print(
        pd.DataFrame(allcuts)
        .query(
            "cap in (-1,0,64) and method in ('learned','simple','bm25','tfidf','characters','likelihood')"
        )
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def run(split, trim):
    start = time.perf_counter()
    model = Estimate()
    rows = []
    early = []
    for bid in ids(split):
        z = Questions(split, bid, model, trim)
        if z.n < 2:
            continue
        r, e = workload(z, bid)
        rows += r
        early += e
        print(bid, z.n, len(z.correct), round(time.perf_counter() - start, 2), flush=True)
    root = "address_" + split + ("_short" if trim else "")
    report(rows, early, root)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key.split("_")[0], 24 if key.endswith("_short") else 0)

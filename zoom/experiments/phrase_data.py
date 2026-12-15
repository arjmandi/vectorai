"""Construct word-level features and training-only alignment supervision."""

import argparse
import json
import time
from collections import Counter

import numpy as np
from rapidfuzz.distance import LCSseq

from src.accounts import DATE, MONTH, WORDS
from src.word_graph import FREQUENT, QUALIFIERS, STRIP, context

from .accounts_data import HOME, refs
from .common import write
from .phrase_inputs import P


def features(tokens, ends, sentences, prior):
    n = len(tokens)
    pos = np.arange(n)
    starts = np.r_[0, ends[:-1]]
    price = np.diff(np.r_[0, ends])
    owner = np.repeat(np.arange(len(ends)), price)
    assert len(owner) == n and len(sentences) == len(ends) and len(prior) == len(ends)
    local = pos - starts[owner]
    end = price[owner] - 1 - local
    h = [
        pos / n,
        1.0 - pos / n,
        np.log1p(pos),
        np.log(n - pos),
        local / price[owner],
        end / price[owner],
        np.log1p(local),
        np.log1p(end),
        np.log(price[owner]),
        owner / len(ends),
        np.log1p(owner),
        np.log(len(ends) - owner),
        owner == 0,
        owner == 1,
        owner == 2,
        owner == len(ends) - 1,
        local == 0,
        end == 0,
        np.full(n, np.log(n)),
    ]
    normalized = [STRIP.sub("", s.lower()) for s in tokens]
    cnt = Counter(normalized)
    seen = Counter()
    first = {}
    occur = []
    for i, (word, key) in enumerate(zip(tokens, normalized, strict=True)):
        start = first.setdefault(key, i)
        occur.append(
            [
                len(word),
                len(key),
                key in FREQUENT,
                key in QUALIFIERS,
                word[:1].isupper(),
                word.isupper(),
                word.islower(),
                word.isdigit(),
                word.endswith((";", ":", ".", "?", "!")),
                word.endswith(","),
                ("(" in word or ")" in word),
                "$" in word or "%" in word,
                "-" in word,
                "§" in word,
                '"' in word or "“" in word or "”" in word,
                bool(DATE.search(word)),
                bool(MONTH.fullmatch(key)),
                any(z.isdigit() for z in key),
                len(WORDS.findall(word.lower())),
                np.log(cnt[key]),
                np.log1p(seen[key]),
                np.log(cnt[key] - seen[key]),
                start / n,
                seen[key] == 0,
                seen[key] == cnt[key] - 1,
                owner[start] == 0,
                owner[start] == owner[i],
                cnt[key] == 1,
            ]
        )
        seen[key] += 1
    # Training-document predictions are from disjoint folds. The encoded source has no target input.
    scale = prior.reshape(len(ends), 12)
    return np.column_stack(
        [*h, occur, sentences[owner, 13:19], sentences[owner, 19:30], scale[owner]]
    ).astype("f")


def mark(terms, ref, reverse=False):
    src = [s for t in terms for s in t]
    owners = np.repeat(np.arange(len(terms)), list(map(len, terms)))
    where = np.full(len(src), -1)
    a = src[::-1] if reverse else src
    b = ref[::-1] if reverse else ref
    for tag, i, j, k, stop in LCSseq.opcodes(a, b):
        if tag == "equal":
            where[i:j] = np.arange(k, stop)
    if reverse:
        where = where[::-1]
        where[where >= 0] = len(ref) - 1 - where[where >= 0]
    kept = where >= 0
    hits = np.bincount(owners[kept], minlength=len(terms))
    join = kept[1:] & kept[:-1] & (np.diff(where) == 1) & (np.diff(owners) == 1)
    linked = np.bincount(owners[:-1][join], minlength=len(terms))
    return np.stack([hits, (hits > 0).astype(float), linked], 1)


def labels(tokens, ref):
    if not ref:
        return np.zeros((len(tokens), 4), "f")
    terms = [WORDS.findall(x.lower()) for x in tokens]
    target = WORDS.findall(ref.lower())
    a = mark(terms, target)
    b = mark(terms, target, True)
    allowed = set(target)
    return np.column_stack([0.5 * (a + b), [sum(t in allowed for t in s) for s in terms]]).astype(
        "f"
    )


def build(split, mode="full", wait=False):
    rows = json.loads((P / f"{split}.json").read_bytes())
    with np.load(HOME / f"data-{split}.npz") as f:
        sen = f["X"]
        begin = f["ptr"]
    with np.load(HOME / f"pred-{split}.npz") as f:
        assert np.array_equal(f["ptr"], begin)
        prior = f["yhat"]
    targets = refs(split) if split == "train" else None
    status = []
    started = time.perf_counter()
    for i in range(0, len(rows), 64):
        src = P / f"{split}-{i}.npz"
        while wait and not src.exists():
            time.sleep(4)
        output = P / f"{mode}-{split}-{i}.npz"
        if output.exists():
            with np.load(output) as x:
                status.append(json.loads(x["info"].item()))
            continue
        tick = time.perf_counter()
        with np.load(src) as f:
            ptr = f["ptr"]
            head, adj, mass = f["head"], f["adj"], f["mass"]
        x = []
        y = []
        graph = []
        reports = []
        mask = []
        for j, (a, b) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            e = i + j
            doc = rows[e]
            t = doc["terms"]
            s = slice(begin[e], begin[e + 1])
            v = features(t, np.array(doc["ends"]), sen[s], prior[s])
            assert len(v) == b - a and np.isfinite(v).all()
            x.append(v)
            values, diag = context(
                t,
                adj[a:b],
                mass[a:b],
                v,
                head[a:b],
                seed=791 + e if mode == "shuffle" else None,
                steps=1 if mode == "step" else 32,
            )
            graph.append(values)
            reports.append(diag)
            if targets is not None:
                mask.append(list(map(bool, targets[e])))
                y.append(np.stack([labels(t, r) for r in targets[e]], 1))
        info = dict(
            split=split,
            first=i,
            n=len(x),
            words=len(head),
            local=x[0].shape[1],
            condition=graph[0].shape[1],
            max_gap=max(r["gap"] for r in reports),
            mean_steps=np.mean([r["steps"] for r in reports]),
            edges=sum(r["edges"] for r in reports),
            seconds=time.perf_counter() - tick,
        )
        temp = output.with_suffix(".temporary.npz")
        np.savez(
            temp,
            x=np.vstack(x).astype("f2"),
            y=np.vstack(y).astype("f2") if y else np.zeros(0),
            has=mask,
            ptr=ptr,
            graph=np.vstack(graph).astype("f2"),
            info=json.dumps(info),
        )
        temp.replace(output)
        status.append(info)
        print(
            mode,
            split,
            i,
            info["words"],
            round(info["mean_steps"], 1),
            round(time.perf_counter() - started, 2),
            flush=True,
        )
    write(f"phrase_{mode}_{split}", status)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    p.add_argument("--mode", choices=["full", "shuffle", "step"], default="full")
    p.add_argument("jobs", nargs="+", choices=["train", "dev", "test"])
    a = p.parse_args()
    for z in a.jobs:
        build(z, a.mode, a.wait)

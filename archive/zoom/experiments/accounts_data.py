"""Locally prepare expert accounts. Targets enter the fitting labels and the evaluator only."""

import argparse
import hashlib
import json
import time
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import LCSseq

from src.accounts import WORDS, Account, features
from src.data import CACHE

from .common import write

HOME = CACHE / "accounts"
LEVELS = ("tiny", "short")
CAPS = (48, 144)


@lru_cache(maxsize=1)
def inputs():
    used = set()
    out, stats = {}, []
    for split in ["test", "dev", "train"]:
        raw = [
            json.loads(line, parse_constant=lambda _: None)
            for line in (CACHE / f"lexsum-{split}.json").read_bytes().splitlines()
            if line.strip()
        ]
        rows = []
        for item in raw:
            text = item["summary/long"]
            digest = hashlib.sha256(" ".join(WORDS.findall(text.lower())).encode()).digest()
            if digest in used:
                continue
            used.add(digest)
            rows.append((text, tuple(item[f"summary/{key}"] or "" for key in LEVELS)))
        out[split] = rows
        stats.append(
            dict(
                split=split,
                provided=len(raw),
                kept=len(rows),
                duplicate=len(raw) - len(rows),
                tiny=sum(bool(y[0]) for _, y in rows),
                short=sum(bool(y[1]) for _, y in rows),
                both=sum(all(y) for _, y in rows),
            )
        )
    return out, stats


@lru_cache(maxsize=3)
def books(split):
    return [Account.parse(text) for text, _ in inputs()[0][split]]


def refs(split):
    return [y for _, y in inputs()[0][split]]


def alignment(segments, ref):
    src = [x for s in segments for x in s]
    who = np.repeat(np.arange(len(segments)), list(map(len, segments)))

    def count(source, target, labels):
        owned = np.zeros(len(src), float)
        for tag, i, j, _, _ in LCSseq.opcodes(source, target):
            if tag == "equal":
                owned[i:j] = 1.0
        return np.bincount(labels, weights=owned, minlength=len(segments))

    return 0.5 * (count(src, ref, who) + count(src[::-1], ref[::-1], who[::-1]))


def labels(doc, ref):
    x = doc.norm
    if not ref.strip():
        return np.full((len(x), 6), np.nan)
    r = WORDS.findall(ref.lower())
    assert len(r)
    size = np.array(list(map(len, x)))
    lcs = np.array([LCSseq.similarity(s, r) for s in x], float)
    full = alignment(x, r)
    adjacent = np.array(
        [LCSseq.similarity(s + x[j + 1], r) if j + 1 < len(x) else 0 for j, s in enumerate(x)],
        float,
    )
    marginal = np.maximum(0.0, adjacent - np.maximum(lcs, np.r_[lcs[1:], 0]))
    return np.column_stack(
        [
            lcs,
            full,
            2 * lcs / (size + len(r)),
            marginal,
            np.minimum(full, np.r_[full[1:], 0]),
            np.full(len(size), len(r)),
        ]
    )


def prepare(split):
    HOME.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    write("accounts_splits", inputs()[1])
    docs = books(split)
    meta = [
        dict(
            split=split,
            docs=len(docs),
            units=sum(len(x.words) for x in docs),
            mean_units=np.mean([len(x.words) for x in docs]),
            mean_words=np.mean([x.words.sum() for x in docs]),
            max_units=max(len(x.words) for x in docs),
            parse=time.perf_counter() - t0,
        )
    ]
    print(meta[0], flush=True)
    tick = time.perf_counter()
    f = []
    for j, d in enumerate(docs):
        f.append(features(d))
        if (j + 1) % 256 == 0:
            print(split, j + 1, round(time.perf_counter() - tick, 2), flush=True)
    ptr = np.r_[0, np.cumsum(list(map(len, f)))]
    meta[0].update(features=f[0].shape[1], encode=time.perf_counter() - tick)
    data = dict(X=np.vstack(f), ptr=ptr)
    if split == "train":
        y = [
            np.stack([labels(doc, r) for r in target], 1)
            for doc, target in zip(docs, refs(split), strict=True)
        ]
        data["Y"] = np.vstack(y)
    np.savez_compressed(HOME / f"data-{split}.npz", **data)
    write(f"accounts_{split}_data", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["train", "dev", "test"])
    a = p.parse_args()
    for part in a.splits:
        prepare(part)

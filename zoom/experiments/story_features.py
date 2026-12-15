"""Cache source-only book features. Reference comparisons here are for training volumes only."""

import argparse
import time

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy.sparse import save_npz

from src.story_signals import LEX, content, normalized, signals

from .common import write
from .story_data import HOME, ids, load, targets


def pairs(terms):
    return set(zip(terms, terms[1:], strict=False))


def credits(words, refs):
    """Three different forecasts per sentence and scale. Strong shrinkage for short spans."""
    n = len(words)
    y = np.zeros((n, 3), "f")
    tokens = []
    for item in refs:
        arr = tuple(LEX.findall(item.lower()))
        subset = [w for w in arr if content(w)]
        tokens.append((set(subset), pairs(arr), pairs(subset), arr))
    for j, w in enumerate(words):
        eligible = [t for t in w if content(t)]
        base = set(eligible)
        both = pairs(w)
        tags = pairs(eligible)
        for q, a, b, seq in tokens:
            y[j, 0] += len(base & q)
            y[j, 1] += len(both & a) + 1.5 * len(tags & b)
            y[j, 2] += LCSseq.similarity(w, seq)
    return y / len(refs)


def labels(ed, data):
    words = normalized(ed.units())
    global_y = credits(words, data["book"])
    local_y = np.full_like(global_y, np.nan)
    j = 0
    for a, b, matched in ed.ranges:
        if matched:
            local_y[a:b] = credits(words[a:b], data["chapters"][j])
            j += 1
    assert j == len(data["chapters"])
    numer = np.column_stack([global_y, local_y])
    return (numer / (ed.costs[:, None] + 4)).astype("f")


def stored(split, bid):
    return HOME / f"{split}-{bid}-signals.npz"


def build(split, bid):
    now = time.perf_counter()
    path = stored(split, bid)
    ed = load(split, bid)
    parsed = time.perf_counter() - now
    t = time.perf_counter()
    raw = signals(ed)
    w = raw.pop("w")
    done = time.perf_counter()
    if split == "train":
        raw["label"] = labels(ed, targets(split, bid))
    used = time.perf_counter() - done
    assert all(np.isfinite(raw[k]).all() for k in ("local", "extra", "central", "adj"))
    save_npz(HOME / f"{split}-{bid}-matrix.npz", w)
    temp = path.with_suffix(".temporary.npz")
    np.savez(
        temp, parse_s=parsed, seconds=done - t, targets_s=used, cost=ed.costs, nnz=w.nnz, **raw
    )
    temp.replace(path)


def run(split, limit=None):
    rows = []
    t = time.perf_counter()
    for j, bid in enumerate(ids(split)[:limit]):
        if not stored(split, bid).exists():
            build(split, bid)
        with np.load(stored(split, bid)) as a:
            meta = {k: a[k].item() for k in ("parse_s", "seconds", "targets_s", "residual", "nnz")}
            rows.append(dict(book=bid, n=len(a["cost"]), words=int(a["cost"].sum()), **meta))
        if j % 5 == 0:
            print(
                split,
                j,
                bid,
                len(a.files),
                rows[-1]["words"],
                round(time.perf_counter() - t, 1),
                flush=True,
            )
    if not limit:
        write("story_source_" + split, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    for part in a.splits:
        run(part, a.limit)

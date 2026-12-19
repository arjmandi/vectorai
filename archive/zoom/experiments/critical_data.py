"""Common critical-gap inputs for a joint verifier. Supervision is restricted to training."""

import argparse
import time
from array import array

import numpy as np
from tokenizers import Tokenizer

from src.contexts import diverse, profiles
from src.data import CACHE, RESULTS
from src.literary import quote

from .common import write
from .relic_data import books, gold, questions

HOME = CACHE / "novel_encoding"


def encode(tok, discussion, doc, candidates, window=5, context=68, cap=160):
    strings = [" ".join(doc[slice(*quote(x, window, len(doc)))]) for x in candidates]
    left, right, *passages = tok.encode_batch(
        [discussion["before"], discussion["after"], *strings], add_special_tokens=False
    )
    prompt = [50281, *left.ids[-context:], 50284, *right.ids[:context], 50282]
    # Opposite sides of the gap are part of the same question. The cloze query
    # never contains the text hidden by the benchmark.
    return [[*prompt, *p.ids[:cap], 50282] for p in passages]


def propose(x, raw, doc, idx, lex, labels, seed):
    # One alternative from lexical features, one from dense, and a third
    # from a randomized tail. Ignore passage overlap with the actual quote.
    rng = np.random.default_rng(seed)
    n = len(doc)
    y = np.zeros((len(idx), 4), dtype="i")
    for j, row in enumerate(idx):
        a, b = labels[row]["repaired"], labels[row]["count"]
        low = max(2, a + b - 3)
        high = min(n - 3, a + 2)
        assert low <= high
        center = int(rng.integers(low, high + 1))
        assert center - 2 <= a and center + 3 >= a + b
        pool = []
        for scored in (lex[j], raw[j]):
            valid = [
                int(np.clip(i, 2, n - 3)) for i in scored if i + 3 <= a - 1 or i - 2 >= a + b + 1
            ]
            if valid:
                k = int(rng.choice([0, 1, 2], p=[0.72, 0.18, 0.10]))
                add = valid[min(k, len(valid) - 1)]
                if not pool or abs(add - pool[0]) > 3:
                    pool.append(add)
        rest = np.concatenate([x[j], lex[j][:24], raw[j][:24], rng.integers(2, n - 2, 60)])
        for k in rng.permutation(rest):
            if len(pool) == 3:
                break
            c = min(n - 3, max(2, int(k)))
            if (c + 3 <= a - 1 or c - 2 >= a + b + 1) and all(abs(c - v) > 3 for v in pool):
                pool.append(c)
        assert len(pool) == 3
        y[j] = [center, *pool]
    return y


def hard(ready=False):
    saved = []
    novels = books()
    y = gold()
    with np.load(CACHE / "letters_train.npz") as f:
        loc = f["ids"]
        byrow = {j: i for i, j in enumerate(f["rows"])}
    for path in sorted(HOME.glob("adapt_*.npz")):
        if path.name.endswith(".partial.npz"):
            continue
        name = path.stem[len("adapt_") :]
        dest = HOME / f"challengers_{name}.npz"
        saved.append(dest)
        if dest.exists():
            continue
        with np.load(path) as a:
            ids = a["rows"]
            pos = a["start"] + 2
            q = a["query"].astype("f")
            d = a["doc"].astype("f")
        with np.load(HOME / f"tail_{name}.npz") as a:
            extra = {i: r for i, r in zip(a["rows"], a["ids"], strict=True)}
        order = np.array([loc[byrow[i]] if i in byrow else extra[i] for i in ids])
        wrong = []
        for j in range(0, len(ids), 48):
            take = slice(j, j + 48)
            feats = q[take] @ d.T
            z = dict(profiles(feats))
            dense = diverse(pos, z["direct"], 40, 2)
            blend = diverse(pos, z["transport"], 40, 2)
            wrong.append(
                propose(blend, dense, novels[name], ids[take], order[take], y, int(ids[j]) + 9052)
            )
        np.savez(dest, rows=ids, centers=np.concatenate(wrong))
        print("alternatives", name, len(ids), flush=True)
    if not ready:
        assert len(saved) == 51
    return saved


def training():
    rows = []
    centers = []
    for path in hard():
        with np.load(path) as a:
            rows.append(a["rows"])
            centers.append(a["centers"])
    idx = np.concatenate(rows)
    assert len(idx) == len(np.unique(idx)) == 26864
    return idx, np.concatenate(centers), np.zeros((len(idx), 4), "f")


def selected(split, k=32):
    import json

    from .annotation_eval import PLAN

    params = json.loads(PLAN.read_text())["stack"]["0"]
    _, c, a = params.split("_")
    with np.load(RESULTS / f"annotation_{split}.npz") as f:
        loc = f["loc"]
        scores = f["cover"] + float(c) * f["center"] + float(a) * f["adapt_loc"]
        idx = diverse(loc, scores, k, 2)
        sel = idx[:, :, None] == loc[:, None, :]
        assert (sel.sum(2) == 1).all()
        priors = np.take_along_axis(scores, sel.argmax(2), axis=1)
        return f["rows"], idx, priors


def compile_rows(split):
    t0 = time.perf_counter()
    train = split == "adapt"
    rows, centers, prior = training() if train else selected(split)
    q = questions()
    novels = books()
    tok = Tokenizer.from_file(str(CACHE / "ettin" / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    assert [tok.token_to_id(t) for t in ["[CLS]", "[SEP]", "[MASK]"]] == [50281, 50282, 50284]
    tokens = array("H")
    lengths = []
    for i, (r, places) in enumerate(zip(rows, centers, strict=True)):
        query = q[r]
        doc = novels[query["novel"]]
        items = encode(tok, query, doc, places)
        tokens.extend(v for item in items for v in item)
        lengths.extend(map(len, items))
        if (i + 1) % 4096 == 0:
            print(split, i + 1, round(time.perf_counter() - t0, 1), flush=True)
    ptr = np.r_[0, np.cumsum(lengths)]
    assert ptr[-1] == len(tokens) and max(tokens) < 65536
    np.savez(
        HOME / f"critical_{split}.npz",
        rows=rows,
        centers=centers,
        prior=prior,
        ids=np.array(tokens, dtype="u2"),
        ptr=ptr,
    )
    row = dict(
        split=split,
        requests=len(rows),
        sequences=len(lengths),
        tokens=len(tokens),
        avg_length=np.mean(lengths),
        max_length=max(lengths),
        elapsed=time.perf_counter() - t0,
    )
    print(row, flush=True)
    write(f"critical_build_{split}", [row])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=["ready", "adapt", "val", "test"])
    a = p.parse_args()
    for task in a.tasks:
        if task == "ready":
            hard(True)
        else:
            compile_rows(task)

"""Give direct scoring the same term and count transformations and tune chapter normalization."""

import json
import sys
import time
from itertools import product

import numpy as np
import pandas as pd

from src.data import OUT
from src.surprise import Chosen, Recipe

from .address_data import Estimate
from .address_select import Questions, ranking
from .common import bootstrap, write
from .story_data import ids
from .surprise_select import CONFIG

FILE = OUT / "normalization.json"


def selectivity(w, mode):
    d = w.d
    df = np.bincount(d.keys)
    if mode == "df":
        return df[d.keys] / w.n
    if mode == "mass":
        return w.background
    if mode == "sibling":
        return (np.bincount(d.keys, d.count)[d.keys] - d.count + 1) / (
            np.sum(d.count) - d.length[d.doc] + 1
        )
    if mode == "presence":
        return (df[d.keys] + 0.5) / (w.n + 1)
    if mode == "local":
        return d.count / d.length[d.doc]
    raise ValueError(mode)


def energy(w, a, name):
    d = w.d
    v = a**2
    if name == "none":
        return np.ones(w.n)
    if name == "length":
        return d.length**2
    if name == "terms":
        return np.diff(d.ptr).astype(float) ** 2
    if name == "sum":
        return np.bincount(d.doc, a) ** 2
    if name == "cosine":
        return np.bincount(d.doc, v)
    if name == "flat":
        return np.bincount(d.doc, v / (1 + w.idf) ** 2)
    if name == "learned":
        return np.bincount(d.doc, v * w.q * (1 - w.q))
    mode, kind = name.split("-")
    x = selectivity(w, mode)
    if kind == "spread":
        return np.bincount(d.doc, v * x * (1 - x))
    if kind == "moment":
        return np.bincount(d.doc, v * x)
    if kind == "root":
        return np.bincount(d.doc, v * np.sqrt(x))
    if kind == "rare":
        return np.bincount(d.doc, v / np.maximum(x, 1e-12) ** 0.25)
    raise ValueError(kind)


def grid():
    yield ("lift", "log", "none", 0.0)
    for weight, read in product(
        ["lift", "bm", "tfidf", "square", "poisson", "specific"], ["binary", "log", "term"]
    ):
        yield (weight, read, "none", 0.0)
        for mode, exponent in product(
            ["length", "terms", "sum", "cosine", "flat"], [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
        ):
            yield (weight, read, mode, exponent)
        for mode, kind, exp in product(
            ["mass", "sibling", "df", "presence", "local"],
            ["moment", "root", "spread"],
            [0.5, 0.75, 1, 1.25],
        ):
            yield (weight, read, mode + "-" + kind, exp)


def scoring(z, w, candidates):
    matrix = {}
    norm = {}
    responses = []
    for weight, read, mode, power in candidates:
        if (weight, mode) not in norm:
            v = energy(w, w.weight(weight), mode)
            norm[weight, mode] = np.maximum(v, 1e-16) ** (-0.5)
        if (weight, read) not in matrix:
            matrix[weight, read] = (z.queries[read] @ z.d.records(w.weight(weight)).T).toarray()
        responses.append((matrix[weight, read], norm[weight, mode] ** power))
    return responses


def book_set(split, trim):
    model = Estimate()
    for bid in ids(split):
        z = Questions(split, bid, model, trim)
        if z.n >= 2:
            yield int(bid), z, Chosen(z.d, z.pred)


def training():
    t0 = time.perf_counter()
    candidates = list(dict.fromkeys(grid()))
    data = []
    for bid, z, w in book_set("val", 0):
        out = []
        for m, c in scoring(z, w, candidates):
            y = m * c
            top = y.max(1)
            truth = y[np.arange(len(y)), z.correct]
            out.append(z.weights @ ((truth == top) / (y == top[:, None]).sum(1)))
        data.append(out)
        print(bid, len(out), round(time.perf_counter() - t0, 1), flush=True)
    scores = np.mean(data, axis=0)
    options = {
        "simple": int(scores.argmax()),
        "same": max(
            (i for i, (a, b, _, _) in enumerate(candidates) if a == "lift" and b == "log"),
            key=lambda i: scores[i],
        ),
    }
    cfg = {k: candidates[i] for k, i in options.items()}
    for k, i in options.items():
        print(k, candidates[i], scores[i], flush=True)
    FILE.write_text(json.dumps(cfg, indent=2) + "\n")
    write(
        "normalization_val",
        [
            dict(weight=a, read=b, norm=m, power=g, top=scores[i])
            for i, (a, b, m, g) in enumerate(candidates)
        ],
    )


def measure(trim):
    items = {
        **json.loads(FILE.read_bytes()),
        "chosen": ["lift", "log", "learned", 1],
        "cosine": ["lift", "log", "cosine", 1],
        "length": ["lift", "log", "length", 0.5],
        "unnormalized": ["lift", "log", "none", 0],
        "tfidf": ["tfidf", "log", "flat", 1],
    }
    law = Recipe(**json.loads(CONFIG.read_bytes())["all"])
    assert law == Recipe("positive", "lift", "log", 0, "energy", 1, 0)
    rows = []
    for bid, z, w in book_set("test", trim):
        prepared = scoring(z, w, items.values())
        scores = dict(zip(items, prepared, strict=True))
        base, scale = scores["chosen"]
        reference = base * scale
        a, b, h, _ = w.linear(law, None)
        assert np.allclose(reference, (z.queries["log"] @ z.d.records(a).T).toarray())
        assert not b.any() and not h.any()
        for bits in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):
            raw = np.log(scale)
            lo = raw.min()
            step = max((raw.max() - lo) / (2**bits - 1), 1e-15)
            quantized = np.exp(lo + np.rint((raw - lo) / step) * step)
            scores[f"bits_{bits}"] = (base, quantized)
        for key, (matrix, c) in scores.items():
            value = matrix * c
            top, rr = ranking(value, z.correct)
            changed = np.any(
                (value == value.max(1)[:, None]) != (reference == reference.max(1)[:, None]), axis=1
            )
            rows.append(
                dict(
                    book=bid,
                    method=key,
                    n=len(value),
                    top=z.weights @ top,
                    rr=z.weights @ rr,
                    changed=changed.sum(),
                )
            )
    root = "normalization_test" + ("_short" if trim else "")
    write(root + "_books", rows)
    raw = pd.DataFrame(rows)
    top = raw.pivot(index="book", columns="method", values="top")
    entries = []
    for key in top:
        delta, lo, hi = bootstrap((top["chosen"] - top[key]).values, top.index, 5000)
        p = raw[raw.method == key]
        entries.append(
            dict(
                method=key,
                books=len(top),
                n=p.n.sum(),
                top=top[key].mean(),
                rr=p.rr.mean(),
                delta=delta,
                lo=lo,
                hi=hi,
                changed=p.changed.sum(),
            )
        )
    write(root, entries)
    print(root, pd.DataFrame(entries).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            training()
        elif job in {"test", "test_short"}:
            measure(24 if job.endswith("short") else 0)
        else:
            raise ValueError(job)

"""Exhaustive all-title controls. No target passage or book field enters these computations."""

import argparse
import time

import numpy as np

from src.library_policy import rank_local
from src.library_route import Gate, Titles
from src.library_search import METHODS, MiniBook, Proposal

from .common import write
from .dictionary_parity import load
from .library_fit import path, reader
from .library_route import GATE, HOME, original
from .volume_data import BASE, titles


def inputs(part, qs, index, stress):
    a = load("sse")
    q = {"sse": a.encode(qs, True)}
    if stress:
        from .literary_bert import PREFIX, Encoder

        model = Encoder()
        q["bge"] = model.embed([PREFIX + s for s in qs], 256)[0]
        q["raw"] = model.embed(qs, 256)[0]
    else:
        data = []
        for j in titles(part):
            with np.load(BASE / f"bge-{j}.npz") as v:
                data.append((v["q"], v["raw"]))
        for i, k in enumerate(("bge", "raw")):
            q[k] = np.vstack([x[i] for x in data])[index]
    return q


def term(part, stress):
    return part + ("_masked" if stress else "")


def file(part, method, j, stress=False):
    return HOME / f"{term(part, stress)}_{method}_{j}.npz"


def gate(part, stress, steps=0, net=GATE):
    docs, qs, _ = original(part, stress)
    sizes = np.array([len(rows) for rows in docs])
    book = Titles.load(HOME / f"{part}.npz")
    p, c = Gate.load(net).predict(book, qs, steps)
    return sizes, p, c


def score(part, stress, methods):
    docs, qs, index = original(part, stress)
    q = inputs(part, qs, index, stress)
    if not stress:
        book = Titles.from_text(docs)
        book.save(HOME / f"{part}.npz")
    np.savez(HOME / f"queries-{term(part, stress)}.npz", **q)
    rows = []
    for method in methods:
        direct = reader(method, False)
        context = reader(method, True)
        origin = 0
        for j in titles(part):
            start = time.perf_counter()
            book = MiniBook.load(path(j), method)
            score_rows = []
            for base in range(0, len(qs), 64):
                end = min(len(qs), base + 64)
                trial = book.lookup(qs[base:end], {k: a[base:end] for k, a in q.items()}, method)
                mask = np.array([not k.startswith(("mix_", "terms_")) for k in trial.names])
                zap = Proposal(
                    trial.ids,
                    trial.fields[:, :, mask],
                    tuple(k for k, a in zip(trial.names, mask, strict=True) if a),
                )
                indices, scores = rank_local(trial, context, origin)
                other, logit = rank_local(zap, direct, origin)
                score_rows.append(dict(ids=indices, logit=scores, flat=other, simple=logit))
            arrays = {k: np.vstack([row[k] for row in score_rows]) for k in score_rows[0]}
            save = file(part, method, j, stress)
            np.savez(save, **arrays)
            end = time.perf_counter()
            rows.append(
                dict(
                    method=method,
                    j=j,
                    n=len(qs),
                    docs=len(book.words),
                    seconds=end - start,
                    bytes=save.stat().st_size,
                )
            )
            print(method, j, len(book.words), round(end - start, 3), flush=True)
            origin += len(book.words)
    write(f"library_scores_{term(part, stress)}", rows)


class Replay:
    def __init__(self, part, method, stress=False, context=True):
        self.items = []
        for j in titles(part):
            with np.load(file(part, method, j, stress)) as x:
                self.items.append((x["ids"], x["logit"]) if context else (x["flat"], x["simple"]))

    def __call__(self, j, rows):
        ids, s = self.items[j]
        return ids[rows], s[rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("test", "val"))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--masked", action="store_true")
    args = p.parse_args()
    score(args.part, args.masked, args.methods)

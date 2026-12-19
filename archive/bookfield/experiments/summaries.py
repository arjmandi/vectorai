"""Measure selected evidence. This metric deliberately does not grade fluent prose."""

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.field import WEIGHTS, basis, generate, load, solve_grid
from src.memory import SPANS, coefficients, get_level, unit
from src.reader import Reader, choose

from .common import BOOKS, dump, labels, passages, write


def lexrank(text):
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    words = tf.fit_transform(text)
    graph = (words @ words.T).toarray()
    np.fill_diagonal(graph, 0.0)
    prob = graph / np.maximum(graph.sum(1, keepdims=True), 1e-8)
    prob[graph.sum(1) == 0] = 1 / len(text)
    p = np.ones(len(text)) / len(text)
    for _ in range(80):
        p = 0.85 * p @ prob + 0.15 / len(text)
    return p


def event_ids(selected, events):
    return [
        i + 1
        for i, event in enumerate(events)
        if any(int(event["first"]) <= j <= int(event["last"]) for j in selected)
    ]


def evaluate(book, op):
    raw = passages(book)
    events = labels(book, "events")
    reader = Reader(book, "lexical")
    latent = Reader(book, "latent")
    leaf = reader.leaf
    count = np.diff(reader.offsets)
    h = unit(coefficients(leaf.code))
    records = []
    excerpts = {}

    def add(selected, experiment, key, span=1, r=33, output=False):
        selected = np.sort(selected)
        assert len(np.unique(selected)) == len(selected)
        ids = event_ids(selected, events)
        a = h[selected]
        item = dict(
            book=book,
            experiment=experiment,
            ranker=key,
            span=span,
            nodes=r,
            k=len(selected),
            tokens=int(count[selected].sum()),
            coverage=len(ids),
            chapters=len(np.unique(leaf.chapter[selected])),
            pair_similarity=float(np.mean((a @ a.T)[np.triu_indices(len(a), k=1)])),
            event_ids=" ".join(map(str, ids)),
            passages=" ".join(map(str, selected)),
        )
        records.append(item)
        if output:
            excerpts[key] = dict(
                selected=selected.tolist(),
                event_ids=ids,
                lexical=reader.decode(selected),
                latent=latent.decode(selected),
            )

    for span in SPANS:
        m = get_level(book, span)
        q = m.centre()
        s, b = m.params(q)
        c = generate(op, b)
        z = solve_grid(c @ basis(33))
        # Uncapped expansion returns a single representative of each cell.
        add(m.anchors, "expand", "all_anchors", span)
        add(m.anchors[choose(z, 12)], "span", "field", span)
        if span != 1:
            continue
        for r in [2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 4097, 65537]:
            zr = solve_grid(c @ basis(r))
            add(choose(zr, 12), "grid", "field", 1, r)
        lex = lexrank([p["text"] for p in raw])
        rankings = {"field": z, "direct": s, "weighted": b @ WEIGHTS, "lexrank": lex}
        for k in (4, 8, 12, 24, 48):
            # Midpoints of k equal intervals are a strong distribution-free control.
            add(
                ((np.arange(k) + 0.5) * len(s) / k).astype(int), "budget", "uniform", output=k == 12
            )
            for name, scores in rankings.items():
                for balance in [False, True]:
                    add(
                        choose(scores, k, balance),
                        "budget",
                        name + ("_spread" if balance else ""),
                        output=k == 12,
                    )
        # Match a hard maximum number of returned WordPieces as a second control.
        for limit in [400, 900, 1800]:
            for name, scores in rankings.items():
                chosen = []
                left = limit
                for a in choose(scores, len(scores)):
                    if count[a] <= left:
                        chosen.append(a)
                        left -= count[a]
                add(chosen, "cap_" + str(limit), name)
    return records, excerpts


def main():
    torch.set_num_threads(4)
    op = load()
    rows = []
    samples = {}
    for b in BOOKS:
        rec, ex = evaluate(b, op)
        rows += rec
        samples[b] = ex
    write("summaries", rows)
    dump("excerpts", samples)
    for r in rows:
        if r["experiment"] == "budget" and r["k"] == 12:
            print(r["book"], r["ranker"], r["tokens"], r["coverage"], r["chapters"])


if __name__ == "__main__":
    main()

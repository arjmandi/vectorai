"""Measure evidence retrieval without a free-form answer model."""

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.field import analytic, basis, exact_root, generate, load, solve_grid
from src.memory import SPANS, get_level

from .common import BOOKS, TMP, dump, labels, metrics, passages, pooled, ranks, supports, write


def lexical(text, q):
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    tfidf = tf.fit_transform(text)
    count = CountVectorizer()
    x = count.fit_transform(text).astype(float).tocsr()
    length = x.sum(1).A1
    df = (x > 0).sum(0).A1
    idf = np.log(1 + (len(text) - df + 0.5) / (df + 0.5))
    k1 = 1.2
    norm = k1 * (0.25 + 0.75 * length / length.mean())
    x.data = x.data * (1 + k1) / (x.data + np.repeat(norm, np.diff(x.indptr)))
    scores = (count.transform(q) @ x.multiply(idf).T).toarray()
    return {"tfidf": (tf.transform(q) @ tfidf.T).toarray(), "BM25": scores}


def main():
    torch.set_num_threads(4)
    model = load()
    report = []
    grids = []
    sensitivity = []
    individual = []
    examples = {}
    for book in BOOKS:
        golden = supports(book)
        questions = labels(book)
        rows = passages(book)
        qtext = [r["question"] for r in questions]
        raw = pooled(book)
        q = dict(np.load(TMP / f"{book}-questions.npz"))
        bline = lexical([r["text"] for r in rows], qtext)
        for k in raw:
            bline[k] = q[k] @ raw[k].T
        bline["q_to_k"] = q["q"] @ raw["k"].T
        bline["qkv"] = sum(bline[k] for k in ("q", "k", "v")) / 3
        bline["hybrid"] = (
            bline["BM25"] / np.maximum(bline["BM25"].max(1, keepdims=True), 0.001) + bline["hidden"]
        )

        def keep(key, order, span=1, book=book, golden=golden):
            report.append(dict(book=book, model=key, span=span, **metrics(order, golden)))
            if span == 1:
                for i, (r, o) in enumerate(zip(ranks(order, golden), order, strict=True)):
                    individual.append(
                        dict(
                            book=book,
                            question=i + 1,
                            method=key,
                            rank=int(r) if np.isfinite(r) else "",
                            top3=" ".join(map(str, o[:3])),
                        )
                    )

        for key, score in bline.items():
            keep(key, np.argsort(-score, axis=1, kind="stable"))
        examples[book] = []
        for span in SPANS:
            m = get_level(book, span)
            s, b = m.params(q["hidden"])

            def order(scores, m=m):
                return m.anchors[np.argsort(-scores, axis=-1, kind="stable")]

            truth = exact_root(b)
            ref = order(truth)
            keep("projected", order(s), span)
            keep("gradient_exact", ref, span)
            coeff = generate(model, b)
            field = coeff @ basis(33)
            neural = solve_grid(field)
            neural_order = order(neural)
            keep("diffusion", neural_order, span)
            # Credit a correct region separately from a retrieved evidence passage.
            with_region = np.argsort(-neural, axis=1, kind="stable")
            target_cells = [
                set(
                    np.flatnonzero(
                        [
                            any(lo <= g < hi for g in gs)
                            for lo, hi in zip(m.first, m.end, strict=True)
                        ]
                    )
                )
                for gs in golden
            ]
            keep_name = dict(
                book=book, model="region_only", span=span, **metrics(with_region, target_cells)
            )
            report.append(keep_name)
            if span != 1:
                continue
            shuffled = np.random.default_rng(998).permutation(s.shape[1])
            keep("shuffled_field", order(neural[:, shuffled]))
            # A matched shortcut uses the same inputs and no differential equation.
            keep("weighted", order(b @ np.array([0.7, 0.1, 0.1, 0.1], dtype=np.float32)))
            for n in (1, 2, 4, 8, 16, 24):
                for steps in [1, 2, 4, 8] if n == 16 else [4]:
                    vals = solve_grid(
                        (generate(model, b, steps=steps) if steps != 4 else coeff) @ basis(33), n
                    )
                    sensitivity.append(
                        dict(
                            book=book,
                            iterations=n,
                            ddim=steps,
                            mae=abs(vals - truth).mean(),
                            **metrics(order(vals), golden),
                        )
                    )
            for seed in range(10):
                out = solve_grid(generate(model, b, seed=seed) @ basis(33))
                sensitivity.append(
                    dict(
                        book=book,
                        iterations=16,
                        ddim=f"seed-{seed}",
                        mae=abs(out - truth).mean(),
                        **metrics(order(out), golden),
                    )
                )
            for r in (2, 3, 5, 9, 17, 33, 65, 129, 257, 513):
                x = np.linspace(-1, 1, r, dtype="f")
                direct = analytic(b[..., None, :], x)
                for key, grid in [("exact", direct), ("diffusion", coeff @ basis(r))]:
                    out = solve_grid(grid)
                    error = abs(out - truth)
                    residual = np.abs(analytic(b, out))
                    assert np.all(error <= residual / 0.55 + 1e-6)
                    idx = order(out)
                    sorted_out = np.sort(out, axis=-1)[:, ::-1]
                    bounds = residual.max(1) / 0.55
                    certified = (sorted_out[:, 2] - sorted_out[:, 3]) > 2 * bounds + 2e-6
                    same = np.all(
                        np.sort(idx[:, :3], axis=1) == np.sort(ref[:, :3], axis=1), axis=1
                    )
                    assert np.all(~certified | same)
                    grids.append(
                        dict(
                            book=book,
                            model=key,
                            nodes=r,
                            mae=error.mean(),
                            max_error=error.max(),
                            max_velocity=abs(grid - direct).max(),
                            monotone=(np.diff(grid, axis=-1) <= 0).all(-1).mean(),
                            certified_top3=int(certified.sum()),
                            same_top3=int(same.sum()),
                            **metrics(idx, golden),
                        )
                    )
            for i, ques in enumerate(questions):
                examples[book].append(
                    dict(
                        number=i + 1,
                        question=ques["question"],
                        reference=ques["reference"],
                        evidence=sorted(golden[i]),
                        hit=bool(set(neural_order[i, :3]) & golden[i]),
                        top=neural_order[i, :3].tolist(),
                        top_exact=ref[i, :3].tolist(),
                        q_params=b[i, neural_order[i, 0]].tolist(),
                    )
                )
    write("retrieval", report)
    write("grids", grids)
    write("solver", sensitivity)
    write("ranks", individual)
    dump("questions", examples)


if __name__ == "__main__":
    main()

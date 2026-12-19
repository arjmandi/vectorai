"""Calibrate word and semantic heads using only cross-sentence training states."""

import json
from time import perf_counter as clock

import numpy as np
from window_data import ROOT, index, key, material, split_receipt
from window_encode import CACHE, SPLIT, load
from window_head import infer, lift, project

from common import digest, save_json, verify
from interpreter import FIELDS, answer
from machine import attributes, words
from stories import attributes as onehot
from stories import parse

FRAME = CACHE / "frame.npz"
INFO = ROOT / "window-basis.json"
RANK = 128


def frame():
    spec = json.loads(INFO.read_text())
    with np.load(verify(FRAME, spec["sha256"])) as z:
        return dict(z)


def targets(lines):
    vocab = np.array([""] + sorted({w for s in lines for w in s.split()}))
    width = max(len(s.split()) for s in lines)
    ids = words.codes(lines, dict(vocab=vocab, offsets=np.arange(width + 1)))
    slots = [np.unique(ids[:, j]) for j in range(width)]
    offsets = np.cumsum([0] + [len(x) for x in slots])
    labels = np.column_stack(
        [onehot(lines), *[ids[:, j, None] == choices for j, choices in enumerate(slots)]]
    )
    return labels, dict(vocab=vocab, offsets=offsets, values=np.concatenate(slots))


def fit(y, lines):
    labels, table = targets(lines)
    center = y.mean(0, dtype=float)
    a = y - center
    cov = a.T @ a
    val, vec = np.linalg.eigh(cov)
    W = vec @ ((vec.T @ (a.T @ labels)) / (val[:, None] + val[-1] * 1e-5))
    bias = labels.mean(0) - center @ W
    # Span every readout direction. Complete with high-energy orthogonal dimensions.
    q, sv, _ = np.linalg.svd(W, full_matrices=False)
    q = q[:, sv > sv[0] * 1.0e-9]
    assert q.shape[1] < RANK
    cov -= q @ (q.T @ cov)
    cov -= (cov @ q) @ q.T
    _, complement = np.linalg.eigh(cov)
    P = np.column_stack((q, complement[:, ::-1][:, : RANK - q.shape[1]]))
    np.testing.assert_allclose(P.T @ P, np.eye(RANK), atol=1.0e-9)
    np.testing.assert_allclose(P @ (P.T @ W), W, atol=1.0e-9)
    return dict(
        **table,
        center=center.astype("f4"),
        basis=P.astype("f4"),
        weights=W.astype("f4"),
        intercept=bias.astype("f4"),
    ), q.shape[1]


def truth(lines):
    fs = list(map(parse, lines))
    return np.array(
        [[names.index(x) if x else -1 for names, x in zip(FIELDS, f, strict=True)] for f in fs]
    )


def score(f, lines, qs):
    correct = verified = 0
    fs = attributes.typed(f)
    for q in qs:
        r = answer(fs, q.question, q.prefix)
        if r.answer == q.answer:
            correct += 1
            if set(q.support) == set(r.evidence) and all(
                fs[i] == parse(lines[i]) for i in q.support
            ):
                verified += 1
    return dict(n=len(qs), answers=correct, strict=verified)


def evaluate(y, table, lines, qs, pairs):
    f, t = infer(y, table)
    code = words.codes(lines, table)
    true = truth(lines)
    ref = lift(project(y, table), table)
    g, r = infer(ref, table)
    # Diagnostic using posterior means from these very test labels, prohibited as an actual decoder.
    _, inv, counts = np.unique(lines, return_inverse=True, return_counts=True)
    byline = np.zeros((len(counts), y.shape[1]))
    np.add.at(byline, inv, y)
    byline /= counts[:, None]
    zero = y.astype(float) - y.mean(0, dtype=float)
    centered = float(np.sum(zero**2))
    denom = float(np.sum(y * y, dtype=float))
    sse = float(np.sum((y - ref) ** 2, dtype=float))
    lost = float(np.sum((byline[inv] - y) ** 2))
    return dict(
        n=len(y),
        facts=int((f == true).all(1).sum()),
        bad=int((f != true).any(1).sum()),
        clauses=int((t == code).all(1).sum()),
        changes_after_projection=int(((g != f).any(1) | (t != r).any(1)).sum()),
        distinct=len(counts),
        repeat_rows=int(counts[counts > 1].sum()),
        centered=centered,
        energy=denom,
        projection_err=sse,
        projection_rrse=100 * np.sqrt(sse / denom),
        projection_centered=100 * np.sqrt(sse / centered),
        within_sentence=lost,
        within_share=100 * lost / centered,
        bench=score(f, lines, qs),
        literal=score(true, lines, qs),
        pairs=score(f, lines, pairs),
    )


def main():
    data = index()
    assert json.loads(SPLIT.read_text()) == split_receipt(data)
    outcome = {}
    for subset, v in [("train", "original"), ("dev", "original"), ("dev", "edited")]:
        y, info = load(subset, v)
        lines, _, qs, pairs = material(data, subset, v)
        assert info["source"] == key(lines)
        if subset == "train":
            s = clock()
            table, rank = fit(y, lines)
            np.savez(FRAME, **table)
            outcome = dict(
                rank=rank,
                channels=RANK,
                fit_s=clock() - s,
                sha256=digest(FRAME),
                bytes=FRAME.stat().st_size,
            )
        name = subset + "-" + v
        outcome[name] = evaluate(y, table, lines, qs, pairs)
        print(name, outcome[name], flush=True)
    save_json(INFO, outcome)


if __name__ == "__main__":
    main()

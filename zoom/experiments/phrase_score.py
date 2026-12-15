"""Re-read an independent question from dot products and source addresses alone."""

import json
import sys
import time

import numpy as np

from src.data import CACHE, OUT, squad
from src.phrases import decode, projection, quantize, score_docs

from .common import bootstrap, score, write
from .dense_encode import arrays


def f1data(split, rows, candidates, span):
    d = squad(split)
    y = candidates == d.labels[rows, None]
    em = np.empty(y.shape)
    f1 = np.empty_like(em)
    for i, j in np.ndindex(y.shape):
        a, b = span[i, j, :2].astype(int)
        em[i, j], f1[i, j] = score(d.docs[candidates[i, j]][a:b], d.refs[rows[i]])
    return np.stack([em, f1, y, f1 * y], -1)


def report(split):
    docs, ptr, off, q, ix = arrays(split)
    prior = np.load(CACHE / f"{split}-rank.npz")
    b, ids = prior["b"][ix, :8], prior["prior"][ix, :8]
    start = time.perf_counter()
    spans = score_docs(docs, ptr, off, q, ids)
    np.save(CACHE / f"{split}-phrase-scores.npy", spans)
    print(split, "exact", spans.shape, time.perf_counter() - start, flush=True)
    data = f1data(split, ix, ids, spans)
    table = []
    for scale in [0, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 15]:
        scores = spans[:, :, 2] + scale * b
        for depth in [1, 2, 4, 8]:
            w = scores[:, :depth].argmax(1)
            em, f1, hit, grounded = data[np.arange(len(w)), w].mean(0)
            table.append(
                dict(scale=scale, k=depth, n=len(w), em=em, f1=f1, hit=hit, grounded=grounded)
            )
    if split == "tune":
        v = max((r for r in table if r["k"] == 8), key=lambda x: x["grounded"])
        (OUT / "phrase.json").write_text(json.dumps({"scale": v["scale"]}, indent=2) + "\n")
    scale = json.loads((OUT / "phrase.json").read_text())["scale"]
    print([a for a in table if a["scale"] == scale and a["k"] == 8], flush=True)
    write(f"densephrases_{split}", table)
    save_meta(split, ix, ids, spans, data, scale, b)


def save_meta(split, ix, ids, spans, data, scale, b):
    scores = spans[:, :, 2] + scale * b
    w = scores.argmax(1)
    np.savez(
        CACHE / f"{split}-phrase-out.npz",
        rows=ix,
        candidates=ids,
        spans=spans,
        data=data,
        w=w,
        prior=b,
    )


def moments(X):
    s = np.zeros((X.shape[1], X.shape[1]), "d")
    for i in range(0, len(X), 4096):
        x = X[i : i + 4096].astype("f")
        s += x.T @ x
    return s / len(X)


def compress(split="test", n=2048):
    from .candidates import sample

    docs, ptr, off, q, ix = arrays(split)
    d = squad(split)
    lookup = sample(d, n)
    sel = np.argsort(ix)[lookup]
    q = q[sel]
    base = np.load(CACHE / f"{split}-phrase-out.npz")
    ids, b, exact, data, w = [base[k][sel] for k in ["candidates", "prior", "spans", "data", "w"]]
    scale = json.loads((OUT / "phrase.json").read_text())["scale"]
    ref = exact[:, :, 2]
    allq = np.load(CACHE / "tune-phrase-q.npz")["q"]
    qcov = moments(allq.reshape(-1, 768))
    dcov = moments(docs)
    table = []

    def evaluate(tag, width, bits, D, Q, encsize, ratio):
        size = encsize + off.nbytes + ptr.nbytes
        t = time.perf_counter()
        z = score_docs(D, ptr, off, Q, ids)
        dur = time.perf_counter() - t
        s = z[:, :, 2]
        win = (s + scale * b).argmax(1)
        i = np.arange(len(win))
        same = (win == w) & (z[i, win, :2] == exact[i, w, :2]).all(1)
        truth = f1data(split, lookup, ids, z)[i, win]
        delta = truth[:, 1] - data[i, w, 1]
        a, lower_ci, u = bootstrap(delta, d.cluster[lookup])
        row = dict(
            projection=tag,
            width=width,
            bits=bits,
            rows=len(i),
            relative_loss=ratio,
            bytes=size,
            query_seconds=dur,
            rms=np.sqrt(np.mean((s - ref) ** 2)),
            agreement=same.mean(),
            em=truth[:, 0].mean(),
            f1=truth[:, 1].mean(),
            hit=truth[:, 2].mean(),
            grounded=truth[:, 3].mean(),
            diff=a,
            lo=lower_ci,
            hi=u,
        )
        table.append(row)
        print(
            tag,
            width,
            bits,
            round(row["rms"], 3),
            round(row["agreement"], 4),
            round(row["f1"], 4),
            round(dur, 2),
            flush=True,
        )

    evaluate("full", 768, 16, docs, q, docs.nbytes, 0)
    for tag in ["pca", "query"]:
        A, B, vals = projection(dcov, qcov if tag == "query" else None)
        for width in [32, 64, 128, 256, 384]:
            f = np.empty((len(docs), width), "f")
            for j in range(0, len(docs), 4096):
                f[j : j + 4096] = docs[j : j + 4096].astype("f") @ A[:, :width]
            qq = q @ B[:, :width]
            for bits in [16, 8, 4]:
                if bits == 16:
                    v = f.astype("e")
                    nbytes = v.nbytes
                else:
                    code, rad = quantize(f, bits)
                    v = decode(code, rad)
                    nbytes = code.nbytes + rad.nbytes
                evaluate(
                    tag,
                    width,
                    bits,
                    v,
                    qq,
                    nbytes + 768 * width * 4,
                    vals[width:].sum() / vals.sum(),
                )
                del v
            del f
            write(f"phrase_compression_{split}", table)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "compress":
            compress()
        else:
            report(s)

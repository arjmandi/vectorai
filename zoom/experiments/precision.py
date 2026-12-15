"""Follow-up after the naive signed codes lost a common component and small contrasts."""

import sys
import time

import numpy as np

from src.data import CACHE, squad
from src.phrases import balanced_projection, bands, projection, score_docs

from .candidates import sample
from .common import bootstrap, write
from .dense_encode import arrays
from .phrase_score import f1data, moments


def transforms(docs):
    qcov = moments(np.load(CACHE / "tune-phrase-q.npz")["q"].reshape(-1, 768))
    dcov = moments(docs)
    mu = np.mean(docs, axis=0, dtype="d")
    return mu.astype("f"), projection(dcov - np.outer(mu, mu), qcov)


def project(docs, mu, A):
    out = np.empty((len(docs), A.shape[1]), "f")
    for j in range(0, len(docs), 4096):
        out[j : j + 4096] = (docs[j : j + 4096] - mu) @ A
    return out


def evaluate(split="test", n=2048):
    docs, ptr, off, q, ix = arrays(split)
    d = squad(split)
    lookup = sample(d, n)
    sel = np.argsort(ix)[lookup]
    q = q[sel]
    base = np.load(CACHE / f"{split}-phrase-out.npz")
    ids, b, exact, data, w = [base[k][sel] for k in ["candidates", "prior", "spans", "data", "w"]]
    mean, geometry = transforms(docs)
    ref = exact[:, :, 2]
    table = []

    def measure(tag, width, precision, D, Q, encsize, ratio):
        size = encsize + off.nbytes + ptr.nbytes
        t = time.perf_counter()
        z = score_docs(D, ptr, off, Q, ids)
        dur = time.perf_counter() - t
        s = z[:, :, 2] + (q @ mean).sum(1, keepdims=True)
        win = (s + b).argmax(1)
        i = np.arange(len(win))
        same = (win == w) & (z[i, win, :2] == exact[i, w, :2]).all(1)
        truth = f1data(split, lookup, ids, z)[i, win]
        a, lower_ci, u = bootstrap(truth[:, 1] - data[i, w, 1], d.cluster[lookup])
        row = dict(
            projection=tag,
            width=width,
            precision=precision,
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
            precision,
            round(row["rms"], 3),
            round(row["agreement"], 4),
            round(row["f1"], 4),
            round(size / 1e6, 2),
            flush=True,
        )

    for tag in ["centered", "balanced", "rotated"]:
        for width in [64, 128, 192, 256, 384]:
            A, B, vals = geometry
            if tag == "centered":
                A, B = A[:, :width], B[:, :width]
            else:
                A, B = balanced_projection(*geometry, width, rotation=(tag == "rotated"))
            D = project(docs, mean, A)
            Q = q @ B
            for label, plan in [
                ("4", [(width, 4)]),
                ("8", [(width, 8)]),
                ("mix", [(32, 8), (width, 4)]),
                ("bands", [(32, 8), (96, 8), (192, 4), (width, 4)]),
            ]:
                if label == "bands" and width < 128:
                    continue
                dec, total = bands(D, plan)
                measure(
                    tag,
                    width,
                    label,
                    dec,
                    Q,
                    total + B.nbytes + mean.nbytes,
                    vals[width:].sum() / vals.sum(),
                )
                del dec
            del D
            write("precision_" + split, table)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])

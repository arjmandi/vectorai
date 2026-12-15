"""Confirm fixed code choices outside the first compression sweep. This reuses the QA panel."""

import numpy as np

from src.data import CACHE, squad
from src.phrases import balanced_projection, bands, score_docs

from .candidates import sample
from .common import bootstrap, write
from .dense_encode import arrays
from .phrase_score import f1data
from .precision import project, transforms


def main():
    split = "test"
    docs, ptr, off, q, ix = arrays(split)
    d = squad(split)
    sel = np.flatnonzero(~np.isin(ix, sample(d, 2048)))
    lookup = ix[sel]
    q = q[sel]
    base = np.load(CACHE / f"{split}-phrase-out.npz")
    ids, b, exact, data, w = [base[k][sel] for k in ["candidates", "prior", "spans", "data", "w"]]
    mean, geometry = transforms(docs)
    table = []

    def measure(name, D, Q, size):
        z = score_docs(D, ptr, off, Q, ids)
        win = (z[:, :, 2] + b).argmax(1)
        i = np.arange(len(win))
        same = (win == w) & (z[i, win, :2] == exact[i, w, :2]).all(1)
        truth = f1data(split, lookup, ids, z)[i, win]
        a, lower_ci, u = bootstrap(truth[:, 1] - data[i, w, 1], d.cluster[lookup])
        row = dict(
            projection=name,
            rows=len(i),
            bytes=size + off.nbytes + ptr.nbytes,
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
            name,
            len(i),
            round(row["agreement"], 4),
            round(row["f1"], 4),
            a,
            lower_ci,
            u,
            flush=True,
        )
        if name == "bands":
            np.savez_compressed(CACHE / "confirm.npz", sel=sel, span=z)

    measure("full", docs, q, docs.nbytes)
    for name, width, rot, plan in [
        ("bands", 384, True, [(32, 8), (96, 8), (192, 4), (384, 4)]),
        ("4-bit", 384, True, [(384, 4)]),
        ("mixed", 256, False, [(32, 8), (256, 4)]),
    ]:
        A, B = balanced_projection(*geometry, width, rotation=rot)
        dec, total = bands(project(docs, mean, A), plan)
        measure(name, dec, q @ B, total + B.nbytes + mean.nbytes)
        del dec
    write("precision_confirm", table)


if __name__ == "__main__":
    main()

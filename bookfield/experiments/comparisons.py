"""Conventional comparisons for the key-value sketch and paired question outcomes."""

import numpy as np
from scipy.stats import binomtest

from src.attention_flow import read_head

from .common import BOOKS, OUT, read, token, write
from .compress_head import compress, error


def main():
    report = []
    for b in BOOKS:
        q, k, v = [np.asarray(token(b, f)[:, :32], "f") for f in ("q", "k", "v")]
        qs = q[np.random.default_rng(550).choice(len(q), 256, replace=False)].copy()
        ref = read_head(qs, k, v, np.ones(len(k)), mode="softmax")
        for n in (8, 64, 512, 4096):
            with np.load(OUT / f"{b}-head-{n}.npz") as c:
                m = dict(c)
            groups = np.array_split(np.arange(len(k)), n)
            for name, memo in [("key_partition", m), ("local_means", compress(k, v, groups))]:
                out = read_head(qs, **memo, mode="softmax")
                report.append(dict(book=b, n=n, method=name, seed="", **error(out, ref)))
            for seed in range(10):
                take = np.random.default_rng(368 + seed).choice(len(k), n, replace=False)
                out = read_head(qs, k[take], v[take], np.ones(n), mode="softmax")
                report.append(dict(book=b, n=n, method="sample", seed=seed, **error(out, ref)))
            print(
                b,
                n,
                report[-12]["relative"],
                report[-11]["relative"],
                np.mean([a["relative"] for a in report[-10:]]),
            )
    write("sketch_controls", report)
    matrix = {}
    for row in read("ranks"):
        matrix.setdefault(row["method"], []).append(int(row["rank"]) <= 3)
    outcomes = []
    for name in ["diffusion", "weighted"]:
        a = np.array(matrix[name], int)
        for key, pred in matrix.items():
            b = np.array(pred, int)
            d = a - b
            win = int((d == 1).sum())
            loss = int((d == -1).sum())
            # Resample questions within each text. These are sensitivity intervals on this probe set.
            rng = np.random.default_rng(907)
            sample = np.concatenate(
                [rng.choice(chunk, (10000, len(chunk)), replace=True) for chunk in np.split(d, 2)],
                axis=1,
            ).mean(1)
            outcomes.append(
                dict(
                    method=name,
                    control=key,
                    n=len(a),
                    a=int(a.sum()),
                    b=int(b.sum()),
                    gain=win,
                    loss=loss,
                    difference=float(d.mean()),
                    lower=float(np.quantile(sample, 0.025)),
                    upper=float(np.quantile(sample, 0.975)),
                    binomial_p=binomtest(win, win + loss).pvalue if win + loss else 1.0,
                )
            )
    write("pairs", outcomes)


if __name__ == "__main__":
    main()

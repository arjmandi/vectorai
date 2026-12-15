"""Give fixed book readers the best retrospective two-arm mixture at the same work."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .common import hull, write


def menu(kind, part):
    if kind == "guide":
        df = pd.read_csv(RESULTS / f"guide_{part}_by_book.csv")
        df = df.loc[df.subset == "primary"].copy()
        df["fee"] = df.tokens
        df["normal"] = 1
        arms = [
            v
            for v in df.method.unique()
            if v.startswith(("prefix_", "revise_")) or v in ("base", "bare", "full")
        ]
        return df, arms, ["r1"]
    df = pd.read_csv(RESULTS / f"acquire_{part}_books.csv")
    cfg = json.loads((OUT / "acquire_choice.json").read_text())
    arms = df.loc[df.family.isin(["all", "local"]), "name"].unique().tolist()
    core = [cfg["primary"], cfg["choices"]["upside"]["half"], cfg["choices"]["queue"]["half"]]
    df["fee"] = df.price
    df["normal"] = df.full
    return (
        df.drop(columns=["method"]).rename(columns={"name": "method"}),
        arms,
        list(dict.fromkeys(core)),
    )


def smooth(x, y, budget):
    """One upper concave envelope per resampled book mix."""
    best = np.max(np.where(x <= budget, y, -np.inf), axis=1)
    for i in range(x.shape[1]):
        a = x[:, i : i + 1]
        m = (a < budget) & (x > budget)
        if not m.any():
            continue
        p = np.divide(x - budget, x - a, out=np.zeros_like(x), where=m)
        linear = p * y[:, i : i + 1] + (1 - p) * y
        best = np.maximum(best, np.max(np.where(m, linear, -np.inf), axis=1))
    return best


def control(kind, part):
    df, arms, compare = menu(kind, part)
    df["mean"] = df[["p8", "p32", "w1024"]].mean(axis=1)
    allnames = arms + compare
    df = df[df.method.isin(allnames)]

    def matrix(k):
        return df.pivot(index="book", columns="method", values=k)[allnames].to_numpy(dtype=float)

    fees = matrix("fee")
    names = matrix("normal")
    n = len(fees)
    valid = np.isfinite(matrix("p8")).all(1)
    assert valid.sum() == n or (kind == "acquire" and part == "test" and valid.sum() == n - 1)
    rng = np.random.default_rng(59100)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=5000)])
    cost = (weights @ fees) / (weights @ names)
    unit = weights[:, valid]
    assert (unit.sum(1) > 0).all()
    for k in ("p8", "p32", "w1024", "mean"):
        y = (unit @ matrix(k)[valid]) / unit.sum(1, keepdims=True)
        for col, method in enumerate(compare, len(arms)):
            b = cost[:, col : col + 1]
            x = cost[:, : len(arms)]
            z = y[:, : len(arms)]
            frontier = smooth(x, z, b)
            value, i, j, p = hull(x[0], z[0], b[0, 0])
            assert abs(value - frontier[0]) < 1e-8
            delta = y[:, col] - frontier
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            yield dict(
                panel=kind,
                method=method,
                metric=k,
                books=n,
                quality=int(valid.sum()),
                budget=b[0, 0],
                value=y[0, col],
                static=value,
                delta=delta[0],
                lo=lo,
                hi=hi,
                a=arms[i],
                b=arms[j],
                weight_a=p,
                arms=len(arms),
            )


if __name__ == "__main__":
    for part in sys.argv[1:]:
        write(f"book_controls_{part}", [r for k in ("guide", "acquire") for r in control(k, part)])

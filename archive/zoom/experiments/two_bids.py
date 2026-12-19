"""Operating points on training data only, with the full table of available reviews."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import pandas as pd

from src.two_reader import finish
from src.two_sentences import metric
from src.twowiki import HOME

from .common import write
from .two_load import load
from .two_titles import tasks

FEES = (
    0,
    0.00002,
    0.00005,
    0.0001,
    0.0002,
    0.0003,
    0.0005,
    0.00075,
    0.001,
    0.0015,
    0.002,
    0.003,
    0.004,
    0.005,
    0.0065,
    0.008,
    0.01,
    0.015,
    0.02,
    0.025,
    0.035,
    0.05,
    0.075,
    0.1,
    0.15,
)
MARGINS = (0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 1000)
MASKS = np.arange(16)[:, None] >> np.arange(4) & 1


def sample(p, slow, truth):
    k = len(p.ids)
    scores = np.zeros((16, 2))
    for code in range(1 << k):
        bought = {j: slow[j] for j in range(k) if code >> j & 1}
        scores[code] = metric(finish(p, bought), truth)[:2]
    rates = np.ones((4, 2))
    rates[:k] = p.rates
    lines = np.zeros(4, "i")
    lines[:k] = [a.lines for a in p.fast]
    gaps = np.full(4, np.inf)
    gaps[:k] = [a.margin for a in p.fast]
    return dict(
        scores=scores,
        lines=lines,
        gaps=gaps,
        rates=rates,
        graph=int(p.graph),
        inputs=sum(f.inputs for f in p.fast),
        k=k,
        edges=p.joins,
        correct=int(set(p.titles) == {t for t, _ in truth}),
    )


def gather(release, split, route="quick", margin=1.0, cap=None, keep=False):
    if split not in ("probe", "control"):
        raise ValueError("Training only")
    reader = load(release, complete=True)[0]
    start = perf_counter()
    out = []
    for i, block in enumerate(batched(tasks(split, cap, release=release), 128)):
        panels = reader.propose([q for q, _ in block], route)
        reader.screen(panels)
        active = [p.run("full", 0) for p in panels]
        values = reader.review(panels, active, threshold=margin)
        out.extend(
            sample(p, v, answer) for p, v, (_, answer) in zip(panels, values, block, strict=True)
        )
        if i % 20 == 0:
            print(split, route, release, i, len(out), round(perf_counter() - start, 3), flush=True)
    data = {k: np.array([s[k] for s in out]) for k in out[0]}
    if keep:
        path = HOME / f"offers-{split}-{release}-{route}.npz"
        np.savez_compressed(path, **data)
    return data


def prepare(data):
    n = len(data["k"])
    lines, (first, last) = data["lines"], data["rates"].transpose(2, 0, 1)
    whole = (1 << data["k"]) - 1
    keep = np.arange(16)[None, :] <= whole[:, None]
    work = lines @ MASKS.T
    units = (lines + 3) @ MASKS.T + 6 * (1 - data["graph"][:, None]) * (work > 0)
    # Use scalar product order to agree with the live implementation.
    joint = np.ones((n, 16))
    for j in range(4):
        joint *= np.where(MASKS[None, :, j], last[:, j, None], first[:, j, None])
    joint -= joint[:, :1]
    add = (last - first) @ MASKS.T
    risk = (1 - first) @ MASKS.T
    full = joint.copy()
    full[(np.arange(16)[None, :] != whole[:, None]) & (np.arange(16)[None, :] != 0)] = -np.inf
    return dict(
        n=n,
        selected=np.arange(n),
        keep=keep,
        whole=whole,
        work=work,
        units=units,
        benefit=dict(joint=joint, gain=add, risk=risk, whole=full),
        scores=data["scores"],
        gaps=data["gaps"],
        lines=lines,
    )


def index(ctx, method, price):
    full = ctx["whole"]
    if method in ctx["benefit"]:
        val = ctx["benefit"][method] - price * ctx["units"]
        val[~ctx["keep"]] = -np.inf
        # Tie-break on cost and then on canonical ordinal code.
        maxima = val.max(1, keepdims=True)
        return np.argmin(np.where(val == maxima, ctx["units"], 1 << 30), axis=1)
    if method == "full":
        return full
    if method == "none":
        return np.zeros_like(full)
    if method == "long":
        return (ctx["lines"] > 1) @ (1 << np.arange(4))
    if method in ("margin", "all_low", "unresolved"):
        active = ctx["gaps"] < (1e4 if method == "unresolved" else price)
        if method == "all_low":
            return active.any(1) * full
        return active @ (1 << np.arange(4))
    raise ValueError(method)


def assessment(ctx, method, price):
    code = index(ctx, method, price)
    pos = ctx["selected"], code
    v = ctx["scores"][pos]
    complete = ctx["selected"], ctx["whole"]
    reference = ctx["scores"][complete]
    costs = ctx["units"]
    return dict(
        method=method,
        price=price,
        n=len(code),
        em=v[:, 0].mean(),
        f1=v[:, 1].mean(),
        questions=(code > 0).sum(),
        reviewed=ctx["work"][pos].sum(),
        fraction=ctx["work"][pos].sum() / ctx["work"][complete].sum(),
        effort=costs[pos].sum() / costs[complete].sum(),
        lost=(v[:, 0] < reference[:, 0]).sum(),
        gained=(v[:, 0] > reference[:, 0]).sum(),
    )


def grid(ctx):
    for method in ("full", "none", "long", "unresolved"):
        yield assessment(ctx, method, 0)
    for method in ("margin", "all_low"):
        for gap in MARGINS:
            yield assessment(ctx, method, gap)
    for method in ("joint", "risk", "whole", "gain"):
        for rate in FEES:
            yield assessment(ctx, method, rate)


def main(split, release, route="quick", margin="1"):
    data = gather(release, split, route, float(margin), keep=True)
    print(
        "counts", len(data["k"]), data["correct"].mean(), data["graph"].sum(), data["inputs"].sum()
    )
    ctx = prepare(data)
    scores = list(grid(ctx))
    write(f"twowiki_bids_{split}_{release}_{route}", scores)
    z = pd.DataFrame(scores)
    print(z.iloc[:4].round(5).to_string(index=False))
    for frac in [0.025, 0.10, 0.25, 0.50]:
        best = (
            z[z.fraction <= frac]
            .sort_values(["em", "fraction"], ascending=[False, True])
            .drop_duplicates("method")
        )
        print(frac, best.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Paired timing, actual source memberships, and semantic tests for the active law."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .origin_fit import path
from .origin_live import document
from .pivot_eval import get_book, records, statistics

CAPS = (8, 32, 1024, 256, 512, 1024, 1536)
GROUPS = (("count", slice(0, 2)), ("single", slice(2, 3)), ("nested", slice(3, 7)))
GUARD = ("all_sparse", "sparse", "ordinary", "unchanged")
VALUES = ("complete", "fraction", "any", "words", "shown", "empty")


def grade(meta, method, show):
    hit = meta["hit"]
    cost = meta["cost"]
    needed = meta["needed"]
    bits = np.bitwise_or.reduce(hit[:, None, :] * show, axis=2)
    charged = (cost[:, None, :] * show).sum(2)
    size = show.sum(2)
    assert np.all(size[:, :2] == CAPS[:2])
    if (
        np.any(show[:, 0] & ~show[:, 1])
        or np.any(show[:, 3:-1] & ~show[:, 4:])
        or (charged[:, 2:] > CAPS[2:]).any()
    ):
        raise ValueError("Membership or budget violation")
    v = statistics(bits, charged, needed[:, None], size, np.zeros_like(size))
    for mode, s in GROUPS:
        yield from records(meta, method, {k: u[:, s] for k, u in v.items()}, mode, CAPS[s])


def inspect(tag, blocks):
    cases = blocks.method.unique()
    rows = []
    changes = []
    for j in blocks.book.unique():
        with np.load(path(j)) as v:
            ids = v["ids"]
        meta = get_book(j, ids)
        with np.load(document(tag, j)) as v:
            loc = v["indices"]
            data = {k: np.unpackbits(v[k], axis=2).astype(bool) for k in cases}
        for key in ("cost", "needed", "hit", "live"):
            meta[key] = meta[key][loc]
        meta["groups"] = {k: a[loc] for k, a in meta["groups"].items()}
        meta["n"] = len(loc)
        for k, r in data.items():
            rows.extend(grade(meta, k, r))
            for base in GUARD:
                if base == k:
                    continue
                other = data[base]
                for mode, s in GROUPS:
                    for m in range(s.start, s.stop):
                        lost = (other[:, m] & ~r[:, m]).sum(1)
                        change = (other[:, m] != r[:, m]).any(1)
                        changes.append(
                            dict(
                                book=j,
                                n=len(loc),
                                model=k,
                                base=base,
                                mode=mode,
                                cap=CAPS[m],
                                changed=change.sum(),
                                lost=lost.sum(),
                            )
                        )
    write(tag + "_books", rows)
    write(tag + "_changes", changes)
    return pd.DataFrame(rows)


def weights(n, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 5000)


def quality(tag, data):
    results = []
    comparisons = []
    for (mode, sub, b), block in data.groupby(["mode", "subset", "cap"]):
        keys = dict(mode=mode, subset=sub, cap=b)
        if block.duplicated(["book", "method"]).any():
            raise ValueError("Nonunique method")
        a = block.sort_values(["method", "book"])
        m = sorted(block.method.unique())
        n = block.book.nunique()
        count = a.n.to_numpy().reshape(len(m), n)
        assert np.all(count[0] == count)
        x = a[list(VALUES)].to_numpy().reshape(len(m), n, len(VALUES))
        mean = np.average(x, axis=1, weights=count[0])
        macro = x.mean(1)
        for i, k in enumerate(m):
            results.append(
                dict(
                    **keys,
                    method=k,
                    n=count[0].sum(),
                    titles=n,
                    **dict(zip(VALUES, mean[i], strict=True)),
                    macro_complete=macro[i, 0],
                    macro_fraction=macro[i, 1],
                )
            )
        if sub not in ("primary", "hop1", "hop4", "distant", "corrected", "denominator"):
            continue
        take = weights(n, 6723) * count[0]
        u = take / take.sum(1, keepdims=True)
        for k in GUARD:
            i = m.index(k)
            delta = x[i, None, :, :2] - x[:, :, :2]
            lo, hi = np.quantile(
                u @ delta.transpose(1, 0, 2).reshape(n, -1), [0.025, 0.975], axis=0
            ).reshape(2, len(m), 2)
            for j, ref in enumerate(m):
                if i == j:
                    continue
                for t, c in enumerate(VALUES[:2]):
                    comparisons.append(
                        dict(
                            **keys,
                            method=k,
                            base=ref,
                            metric=c,
                            delta=mean[i, t] - mean[j, t],
                            low=lo[j, t],
                            high=hi[j, t],
                            macro=macro[i, t] - macro[j, t],
                        )
                    )
    write(tag + "_quality", results)
    write(tag + "_diff", comparisons)
    scores = pd.DataFrame(results)
    a = scores[(scores["mode"] == "count") & (scores["subset"] == "primary")].pivot(
        index="method", columns="cap", values=["complete", "fraction"]
    )
    a.columns = ["".join(map(str, c)) for c in a.columns]
    return a


def billing(tag, block, scores):
    setup = pd.read_csv(RESULTS / (tag + "_setup.csv"))
    parity = pd.read_csv(RESULTS / (tag + "_parity.csv"))
    if parity["diff"].sum() or (parity.text == 0).any():
        raise RuntimeError("Decision discrepancies")
    bits = block.groupby("method")[
        [
            "n",
            "total",
            "base",
            "base_calls",
            "design",
            "predict",
            "calls",
            "output",
            "bytes",
            "pairs",
            "starts",
            "waves",
            "peak",
        ]
    ].sum()
    bits["prefill"] = setup.load.sum()
    bits["special"] = setup.edge_index.sum() + setup.models.sum()
    # Display common reload and a deliberately inclusive setup separately.
    bits["ms"] = bits.total * 1000 / bits.n
    bits["per"] = bits.pairs / bits.n
    bits["rounds"] = bits.waves / bits.n
    bits["initial"] = bits.total + bits.prefill + bits.special
    bits["peak_rounds"] = block.groupby("method").max_waves.max()
    bits["p95"] = (
        block.assign(elapsed=1000 * block.total / block.n).groupby("method").elapsed.quantile(0.95)
    )
    bits = bits.join(scores)
    for name in ("sparse", "all_sparse"):
        delta = (scores.loc[name] - scores).max(axis=1).clip(lower=0.0)
        bits["deficit_" + name] = delta
        bits["safe_" + name] = delta <= 0.01 + 1e-12
    write(tag, bits.reset_index().to_dict("records"))
    paid = block.pivot_table(index="book", columns="method", values="total", aggfunc="sum")
    if paid.isna().any().any():
        raise ValueError("Missing timer")
    prep = setup.set_index("book").loc[paid.index]
    common = prep.load + prep.edge_index + prep.models
    reps = weights(len(paid), 46381)
    samples = pd.DataFrame(reps @ paid.to_numpy(), columns=paid.columns)
    cost = reps @ common.to_numpy()
    rows = []
    for k in bits.index:
        for ref in bits.index:
            if k == ref:
                continue
            ratio = samples[ref] / samples[k]
            p, q = np.quantile(ratio, [0.025, 0.975])
            a, b = np.quantile((samples[ref] + cost) / (samples[k] + cost), [0.025, 0.975])
            rows.append(
                dict(
                    method=k,
                    base=ref,
                    n=bits.n[k],
                    ratio=bits.total[ref] / bits.total[k],
                    low=p,
                    high=q,
                    with_setup=bits.initial[ref] / bits.initial[k],
                    cost_low=a,
                    cost_high=b,
                    delta=bits.total[ref] - bits.total[k],
                    pair_ratio=bits.pairs[ref] / bits.pairs[k] if bits.pairs[k] else -1,
                    allowed=bits.safe_all_sparse[ref],
                )
            )
    write(tag + "_ratios", rows)
    print(
        bits[["total", "ms", "per", "complete8", "complete32", "deficit_all_sparse"]]
        .sort_values("total")
        .round(5)
        .to_string()
    )


def run(phase):
    tag = "origin_live_" + phase
    blocks = pd.read_csv(RESULTS / (tag + "_blocks.csv"))
    data = inspect(tag, blocks)
    scores = quality(tag, data)
    billing(tag, blocks, scores)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        run(job)

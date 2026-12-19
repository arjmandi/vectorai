"""Estimate the measured price of adding a second reader to a known pair ranking."""

import json
import sys
from itertools import product

import numpy as np

from src.bounded_pair import residual, simulate
from src.data import CACHE, OUT, RESULTS

from .common import write
from .pair_net import Pairs


def compare(x, seed=625, n=4000):
    # For differences in paired binary indicators the trinomial resample is exact.
    x = np.asarray(x)
    assert np.isin(x, [-1, 0, 1]).all()
    counts = np.bincount(x.astype(int) + 1, minlength=3)
    v = np.random.default_rng(seed).multinomial(len(x), counts / len(x), size=n)
    lo, hi = np.quantile((v[:, 2] - v[:, 0]) / len(x), [0.025, 0.975])
    return dict(delta=x.mean(), lo=lo, hi=hi, wins=int(counts[2]), losses=int(counts[0]))


def select(tag):
    d = Pairs("tune")
    raw = np.load(CACHE / f"pair-model-tune-{tag}.npy").astype("d")
    u = np.arange(len(raw))
    raw = np.where(np.arange(4)[None, :] < d.n[:, None], raw, 0)
    print(tag, np.quantile(raw, [0.05, 0.25, 0.5, 0.75, 0.95]))
    centers = np.unique(
        np.round(np.quantile(raw[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9]), 2)
    ).tolist() + [0.0]
    result = []
    direct = []
    for shape, lim, scale, center in product(
        ["tanh", "clip", "log"],
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0],
        [0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
        centers,
    ):
        params = dict(shape=shape, limit=lim, scale=scale, center=center)
        z = simulate(d.s, raw, d.n, **params)
        y = d.labels[u, z.winner]
        result.append(
            dict(
                **params,
                correct=int(np.sum(y == 2)),
                reads=z.reads.mean(),
                zero=(z.reads == 0).mean(),
            )
        )
    for scale in [
        0.0,
        0.0625,
        0.125,
        0.25,
        0.33,
        0.5,
        0.66,
        0.8,
        1.0,
        1.2,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        10.0,
        10000.0,
    ]:
        score = d.s + raw * scale
        pred = score.argmax(1)
        direct.append(dict(scale=scale, correct=int(np.sum(d.labels[u, pred] == 2))))
    best = max(result, key=lambda r: (r["correct"], -r["reads"]))
    # Cost follow-up. At most four misses below best out of 2,048 tuning questions.
    economy = min(
        (r for r in result if r["correct"] >= best["correct"] - 4),
        key=lambda r: (r["reads"], -r["correct"]),
    )
    selected = {
        k: {i: r[i] for i in ["shape", "limit", "scale", "center"]}
        for k, r in [("best", best), ("economy", economy)]
    }
    selected["direct"] = max(direct, key=lambda r: r["correct"])["scale"]
    (OUT / f"pair_{tag}.json").write_text(json.dumps(selected, indent=2) + "\n")
    write("pair_select_" + tag, result)
    write("pair_scale_" + tag, direct)
    print("selected", best, economy, selected, flush=True)


def evaluate(split, tag):
    pars = json.loads((OUT / f"pair_{tag}.json").read_text())
    d = Pairs(split)
    x = np.load(CACHE / f"pair-model-{split}-{tag}.npy").astype("d")
    i = np.arange(len(x))
    gap = d.s[:, 0] - d.s[:, 1]
    direct = d.s + pars["direct"] * x
    top = d.labels[:, 0]
    rows = []
    methods = {}

    def add(name, w, work, base=None):
        reads = np.broadcast_to(work, i.shape)
        v = d.labels[i, w]
        methods[name] = np.column_stack([w, reads, v])
        for group, g in [
            ("all", i >= 0),
            ("low_gap", gap < 2),
            ("high_gap", gap >= 2),
            ("late", np.max(d.labels[:, 2:], axis=1) == 2),
        ]:
            a = reads[g]
            delta = (
                compare((v[g] == 2).astype(int) - (top[g] == 2).astype(int))
                if g.any()
                else dict.fromkeys(["delta", "lo", "hi", "wins", "losses"], np.nan)
            )
            rows.append(
                dict(
                    group=group,
                    method=name,
                    n=int(g.sum()),
                    pair_em=(v[g] == 2).mean(),
                    recall=v[g].mean() / 2,
                    reads=a.mean(),
                    p95=np.quantile(a, 0.95) if g.any() else np.nan,
                    zero=(a == 0).mean(),
                    four=(a == 4).mean(),
                    disagreements=int(np.sum(w[g] != base[g])) if base is not None else -1,
                    **delta,
                )
            )
        if not split == "tune":
            print(split, tag, name, round((v == 2).mean(), 5), round(reads.mean(), 4), flush=True)

    add("lexical", np.zeros(len(x), int), 0)
    add("top4_bound", d.labels.argmax(1), 0)
    add("neural_only", np.where(np.arange(4)[None, :] < d.n[:, None], x, -np.inf).argmax(1), d.n)
    for k in [2, 3, 4]:
        add(f"weighted{k}", direct[:, :k].argmax(1), np.minimum(k, d.n))
    for variant in ["best", "economy"]:
        p = pars[variant]
        z = simulate(d.s, x, d.n, **p)
        score = d.s + residual(x, **p)
        full = score.argmax(1)
        add(variant, z.winner, z.reads, full)
        add(variant + "_exhaustive", full, d.n)
        add(variant + "_both", score[:, :2].argmax(1), np.minimum(2, d.n))
        active = gap < p["limit"]
        add(variant + "_route4", np.where(active, full, 0), d.n * active, full)
    for c in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        for k in [2, 4]:
            ask = gap < c
            add(
                f"margin{k}_{c}",
                np.where(ask, direct[:, :k].argmax(1), 0),
                np.minimum(k, d.n) * ask,
            )
    prefix = "pair_" + split + "_" + tag
    write(prefix, rows)
    np.savez_compressed(RESULTS / (prefix + ".npz"), **methods)
    from .common import hull

    a = [r for r in rows if r["group"] == "all"]
    out = []
    for v in ["best", "economy"]:
        item = next(r for r in a if r["method"] == v)
        for group, prefixes in [
            (
                "fixed",
                (
                    "lexical",
                    "weighted",
                    "neural_only",
                    "best_both",
                    "best_exhaustive",
                    "economy_both",
                    "economy_exhaustive",
                ),
            ),
            ("margin", ("lexical", "weighted", "margin")),
        ]:
            pool = [r for r in a if r["method"].startswith(prefixes)]
            work = [r["reads"] for r in pool]
            value, j, k, w = hull(work, [r["pair_em"] for r in pool], item["reads"])
            x0, x1 = pool[j]["method"], pool[k]["method"]
            # Bootstrap a fixed two-corner mixture with no per-question access to correctness.
            diff = (
                (methods[v][:, 2] == 2).astype(float)
                - w * (methods[x0][:, 2] == 2)
                - (1 - w) * (methods[x1][:, 2] == 2)
            )
            uniq, c = np.unique(diff, return_counts=True)
            samples = np.random.default_rng(411).multinomial(len(i), c / len(i), size=4000)
            lo, hi = np.quantile(samples @ uniq / len(i), [0.025, 0.975])
            out.append(
                dict(
                    method=v,
                    group=group,
                    budget=item["reads"],
                    left=x0,
                    right=x1,
                    weight=w,
                    pair_em=item["pair_em"],
                    control=value,
                    diff=diff.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(prefix + "_hull", out)


if __name__ == "__main__":
    tag = sys.argv[1]
    for s in sys.argv[2:]:
        if s == "select":
            select(tag)
        else:
            evaluate(s, tag)

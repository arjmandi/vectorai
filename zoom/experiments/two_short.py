"""Training-only measurements of when the cheap evidence path is trustworthy."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import pandas as pd

from src.two_edges import decide
from src.two_fast import choose, short
from src.two_linear import Linear
from src.two_memory import Vocabulary
from src.two_refine import OBSERVED, refine, round16
from src.two_sentences import conditional, metric, replies
from src.two_titles import Network

from .common import write
from .two_grid import bridges, documents
from .two_refine import first
from .two_titles import get, predict, tasks


def predictions(nets, bundles, link, strategy):
    weight, gate = strategy
    paths = bridges(nets, bundles, link, gate)
    ids = [
        decide(p, e, scores, weight) if p else seq
        for (seq, scores, _, _), (p, e) in zip(bundles, paths, strict=True)
    ]
    return ids


def test(split, release, weight="0.75", gate="2"):
    if split not in ("control", "probe"):
        raise ValueError("No testing on development data")
    c, t = get("count-fit"), get("title-fit")
    link = get("transition")
    memory = Vocabulary.load(release)
    linear = Linear.load(release)
    start, vocab, lookup = first(release), get(f"vocab-{release}"), get(f"lookup-{release}")
    plain, combo = get(f"plain-{release}"), get(f"combo-{release}")
    results, tic = [], perf_counter()
    for i, group in enumerate(batched(tasks(split, release=release), 128)):
        nets = [Network(q) for q, _ in group]
        bundles = documents(nets, c, t)
        ids = predictions(nets, bundles, link, (float(weight), float(gate)))
        base = [conditional(v, chosen) for v, chosen in zip(nets, ids, strict=True)]
        source = [round16(f) for f, _ in base]
        odds = predict(start, source)
        enriched, raw, fast, linear_only = [], [], [], []
        for v, chosen, f, o in zip(nets, ids, source, odds, strict=True):
            old = refine(v, chosen, f, o, memory)
            names = [v.names[j] for j in sorted(chosen)]
            bodies = [v.sentences[j] for j in sorted(chosen)]
            term = linear.coordinates(v.row.question, names, bodies)
            enriched.append(np.column_stack((old[:, :-OBSERVED], term, old[:, -OBSERVED:])))
            raw.append(old)
            fast.append(choose(v.row.question, names, bodies, linear, memory.entries))
            linear_only.append(choose(v.row.question, names, bodies, linear, None))
        forecasts = dict(
            standard=predict(lookup, raw),
            stripped=predict(vocab, [x[:, :-OBSERVED] for x in raw]),
            augmented=predict(combo, enriched),
            surface=predict(plain, [x[:, :-OBSERVED] for x in enriched]),
        )
        for h, ((q, key), (_, addr)) in enumerate(zip(group, base, strict=True)):
            quick = short(q, linear, memory.entries)
            titles = {t for t, _ in key}
            row = dict(
                n=1,
                resolved=int(quick is not None),
                resolved_ok=int(quick is not None and {t for t, j in quick.support} == titles),
                title=int({t for t, _ in addr} == titles),
                margin=fast[h].margin,
                nlines=len(addr),
                small=fast[h].scored,
                read=quick.scored if quick is not None else 0,
            )
            for method, use in (
                ("early", quick.support if quick is not None else ()),
                ("fast", fast[h].support),
                ("linear", linear_only[h].support),
            ):
                row[method], row["f_" + method], _, _ = metric(use, key)
            row["confidence"] = quick.margin if quick else -1.0
            for k, s in forecasts.items():
                for j, threshold in enumerate((0, 0.5, 1, 1.5, 2, 1e5)):
                    use = replies(addr, s[h], threshold)
                    name = f"{k}_{j}"
                    row[name], row["f_" + name], _, _ = metric(use, key)
            results.append(row)
        if i % 20 == 0:
            print(split, release, i, len(results), round(perf_counter() - tic, 3), flush=True)
    df = pd.DataFrame(results)
    summary = []
    for method in ["linear", "fast"] + [f"{k}_{j}" for k in forecasts for j in range(6)]:
        summary.append(dict(method=method, em=df[method].mean(), f1=df["f_" + method].mean()))
    print("counts", len(df), df[["resolved", "resolved_ok", "title", "early"]].sum().to_dict())
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    estimates = []
    for start in ["early", "fast"]:
        margins = df["confidence" if start == "early" else "margin"]
        for limit in [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 1000]:
            keep = margins >= limit
            for fallback in ["standard_2", "augmented_2", "fast", "surface_2"]:
                em = np.where(keep, df[start], df[fallback])
                f1 = np.where(keep, df["f_" + start], df["f_" + fallback])
                estimates.append(
                    dict(
                        route=start,
                        fallback=fallback,
                        threshold=limit,
                        n=len(df),
                        kept=keep.sum(),
                        unneeded=1 - df.loc[~keep, "nlines"].sum() / df.nlines.sum(),
                        em=em.mean(),
                        f1=f1.mean(),
                        lost=((em == 0) & (df[fallback] == 1)).sum(),
                        gained=((em == 1) & (df[fallback] == 0)).sum(),
                    )
                )
    a = pd.DataFrame(estimates)
    print(a[a.fallback == "augmented_2"].round(6).to_string(index=False))
    file = f"twowiki_short_{release}_{split}"
    write(file, summary)
    write(file + "_routes", estimates)


if __name__ == "__main__":
    test(*sys.argv[1:])

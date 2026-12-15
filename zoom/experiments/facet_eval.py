"""Measure shortlist loss, prefix coverage, reading budgets and subgroups on identical questions."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import OUT
from src.reading_budget import audit

from .common import bootstrap, write
from .facet_design import CACHE, load
from .hop_data import titles
from .hop_eval import Evidence, common, order, records
from .hop_fit import gather
from .topic_rank import results
from .volume_data import BASE
from .word_limits import full_labels

PRIMARY = ("p8", "p32", "w1024")
METHODS = (
    "bm",
    "tfidf",
    "dense",
    "late",
    "mixed",
    "flow",
    "local",
    "scrambled",
    "mixed_topic",
    "topic_price",
    "raw192",
    "leveled",
    "prominence",
    "tagged",
    "direct",
    "step",
    "coupled",
    "permuted",
    "prior",
    "novel",
    "logarithmic",
    "later",
    "earlier",
    "direct_price",
    "coupled_price",
    "step_price",
    "adjusted",
    "mixed_base",
)


def priced(ids, score, lengths):
    keep = order(score)
    proposed = gather(ids, keep)
    price = np.log(lengths[proposed])
    return order(-np.logaddexp(0, -gather(score, keep)) - price, proposed)


def policies(j, lengths):
    archive = load(j, ["ids", "raw", "adjusted", "novel", "logarithmic", "prior", "once", "joint"])
    ids = archive["ids"]
    scores = common(j, "volume")
    scores.update(results(j, "volume"))
    for name in METHODS:
        if name in scores:
            yield name, scores[name]
    with np.load(BASE / f"connection-mixed-{j}.npz") as f:
        yield "topic_price", priced(f["ids"], f["topic"], lengths)
    for name in ("adjusted", "novel", "logarithmic"):
        yield name, archive[name]
    yield "raw_mixed", archive["raw"]
    yield "merged", ids
    for name, value in {
        "prior": archive["prior"],
        "earlier": archive["once"][:, :, 0],
        "later": archive["joint"][:, :, 0],
        "sharp_start": archive["once"][:, :, 4],
        "sharp_finish": archive["joint"][:, :, 5],
    }.items():
        yield name, order(value, ids)
    with np.load(CACHE / f"fit-{j}.npz") as f:
        for name in f.files:
            s = f[name]
            yield name, order(s, ids)
            yield name + "_price", priced(ids, s, lengths)
            # Same fitted model restricted to the best 32 candidates of the merged order.
            if name in ("direct", "coupled", "raw192"):
                yield name + "_32", order(s[:, :32], ids[:, :32])


def book(j):
    x, y = records(j, "volume")
    h = Evidence(x, y)
    truth = full_labels(x, y)
    masks = h.subsets("volume")
    rows = []
    for name, ids in policies(j, h.lengths):
        assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0) and ids.shape[1] >= 32
        a = ids[:, :32]
        flag = gather(truth["hits"], a)
        fixed, _, (size, fraction) = audit(
            h.lengths[a], flag, truth["needed"], caps=(512, 1024, 2048)
        )
        measures = {
            f"p{k}": dict(
                full=fraction[:, k] == 1,
                fraction=fraction[:, k],
                any=fraction[:, k] > 0,
                words=size[:, k],
            )
            for k in (1, 3, 5, 8, 16, 32)
        }
        if ids.shape[1] > 32:
            hit = np.bitwise_or.accumulate(gather(truth["hits"], ids), axis=1)
            for k in (64, 128, 192):
                pct = np.bitwise_count(hit[:, k - 1]) / h.needed
                measures[f"p{k}"] = dict(
                    full=pct == 1,
                    fraction=pct,
                    any=pct > 0,
                    words=h.lengths[ids[:, :k]].sum(1),
                )
        measures.update({f"w{k}": val for k, val in fixed.items()})
        for label, mask in masks.items():
            if not mask.any():
                continue
            for cut, v in measures.items():
                rows.append(
                    dict(
                        book=j,
                        method=name,
                        subset=label,
                        cut=cut,
                        n=int(mask.sum()),
                        **{k: v[k][mask].mean() for k in ("full", "fraction", "any", "words")},
                    )
                )
    return rows


def run(part):
    records = []
    for j in titles(part):
        if j != 37:
            records.extend(book(j))
            print(part, j, flush=True)
    tag = "facet_" + part
    table = pd.DataFrame(records)
    mean = (
        table.groupby(["method", "subset", "cut"])
        .agg(
            {
                **{k: "mean" for k in ("full", "fraction", "any", "words")},
                "book": "size",
                "n": "sum",
            }
        )
        .reset_index()
        .rename(columns={"book": "books"})
    )
    mask = table.cut.isin(PRIMARY) & (table.subset == "primary")
    table[mask].to_csv("results/" + tag + "_books.csv", index=False)
    mean.to_csv("results/" + tag + ".csv", index=False)
    source = OUT / "facets.json"
    if part == "val":
        heads = {}
        for cut in PRIMARY:
            options = mean[(mean.subset == "primary") & (mean.cut == cut)]
            if cut != "w1024":
                options = options[~options.method.str.endswith("_price")]
            options = options.sort_values(
                ["full", "fraction", "words", "method"], ascending=[False, False, True, True]
            )
            heads[cut] = options.iloc[0].method
        source.write_text(json.dumps(heads, indent=2) + "\n")
    heads = json.loads(source.read_text())
    print(heads, flush=True)
    stats = []
    for cut in PRIMARY:
        selected = heads[cut]
        for group in ("primary", "hop1", "hop2", "hop3", "hop4", "distant"):
            frame = table[(table.cut == cut) & (table.subset == group)]
            col = frame.pivot(index="book", columns="method", values="full")
            if group == "primary":
                print(
                    cut,
                    col.mean().sort_values(ascending=False).head(6).round(5).to_dict(),
                    flush=True,
                )
            for main in dict.fromkeys([selected, "coupled", "direct", "later", "coupled_price"]):
                for rival in dict.fromkeys([*METHODS, selected]):
                    if rival == main:
                        continue
                    if group != "primary" and rival not in (
                        "mixed",
                        "mixed_topic",
                        "topic_price",
                        "direct",
                        "step",
                        "permuted",
                        "direct_price",
                        "bm",
                        "late",
                    ):
                        continue
                    if main == "later" and rival not in (
                        "prior",
                        "earlier",
                        "novel",
                        "logarithmic",
                        "mixed",
                    ):
                        continue
                    delta = (col[main] - col[rival]).to_numpy()
                    v, lo, hi = bootstrap(delta, col.index.to_numpy(), n=5000)
                    stats.append(
                        dict(
                            cut=cut,
                            method=main,
                            control=rival,
                            subset=group,
                            books=len(col),
                            full=col[main].mean(),
                            baseline=col[rival].mean(),
                            difference=v,
                            lo=lo,
                            hi=hi,
                            wins=int((delta > 0).sum()),
                            losses=int((delta < 0).sum()),
                        )
                    )
    write(tag + "_diff", stats)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)

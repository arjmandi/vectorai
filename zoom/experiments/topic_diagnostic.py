"""Inspect front-door discovery of shared terms and the support ceiling after candidate pruning."""

import sys

import numpy as np
import pandas as pd

from src.connections import Dictionary

from .bridge_topics import arrays, root
from .common import write
from .hop_data import titles
from .hop_eval import records
from .topic_rank import pool


def diagnose(j, task):
    x, y = records(j, task)
    d = Dictionary.build(x["docs"])
    _, s = arrays(j, task)
    with np.load(root(task) / f"topic-mixed-{j}.npz") as r:
        words = r["keys"]
    ranking = pool(s, "mixed", len(x["docs"]))
    positions = np.argsort(ranking, axis=1)
    out = []
    for i, labels in enumerate(y["target"]):
        if not all(y["aligned"][k] for k in labels):
            continue
        row = [y["aligned"][k][0] for k in labels]
        good = np.asarray((d.count[row] > 0).sum(0)).ravel() == len(row)
        keys = words[i]
        rank = max(min(positions[i, ix] for ix in y["aligned"][k]) for k in labels) + 1
        out.append(
            dict(
                book=j,
                hops=y["hops"][i],
                common=good.any(),
                terms=int(good.sum()),
                min_size=d.df[good].min() if good.any() else np.nan,
                top_size=d.df[keys[0]],
                all_docs=len(x["docs"]),
                last=rank,
                **{f"top{k}": good[keys[:k]].any() for k in (1, 3, 8, 32)},
                **{
                    f"complete{k}": float(rank <= k)
                    for k in (8, 16, 32, 64, 96, 128, 256, 512, 1024)
                },
            )
        )
    return out


def evaluate(split, task):
    data = pd.DataFrame([row for j in titles(split) for row in diagnose(j, task)])
    rows = []
    for hops in range(5):
        d = data[data.hops == hops] if hops else data
        for weight in ("question", "book", "primary_book"):
            if weight == "primary_book" and task == "hop":
                continue
            t = d[d.book != 37] if weight == "primary_book" else d
            x = t.drop(columns=["book", "hops"])
            if weight != "question":
                x = x.groupby(t.book).mean()
            rows.append(
                dict(
                    hops=hops,
                    weight=weight,
                    questions=len(t),
                    books=t.book.nunique(),
                    **x.mean().to_dict(),
                )
            )
    write(f"{task}_ceiling_{split}", rows)
    print(
        split,
        task,
        [
            (r["hops"], r["weight"], round(r["complete32"], 3), round(r["complete64"], 3))
            for r in rows
        ],
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[2:]:
        evaluate(job, sys.argv[1])

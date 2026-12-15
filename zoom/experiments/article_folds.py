"""Verify the three-level display rule under an exposure budget against two direct solvers."""

import argparse
import json
import time
from itertools import islice
from math import prod

import numpy as np
import pandas as pd

from src.folding import History
from src.refraction import Writer, fold, fold_blocks, interpolate, stack

from .article_eval import AUDIT, CHOICE, SETTINGS, records
from .common import write


def run(group, n=None):
    rng = np.random.default_rng(719)
    writer = Writer()
    cfg = json.loads(SETTINGS.read_text())["field"]["independent"]
    output = []
    parts = CHOICE if group == "dev" else AUDIT
    examples = records(parts)
    for i, (_, r, embedding) in enumerate(islice(examples, n)):
        g, f, geo, base, _ = writer.prepare(r["sentences"], r["title"], embedding)
        scores = interpolate(writer.quality(g, f, geo, base, "field"), stack(base), cfg["take"])
        lens = f["lens"]
        count = prod(map(len, g.vertices))
        methods = ["screen", "tile"]
        if count <= 5_000_000:
            methods.append("dense")
        decisions = {}
        row = dict(index=i, paths=count)
        for k in rng.permutation(methods):
            now = time.perf_counter_ns()
            if k == "dense":
                h = History(g.vertices, lens)
                choice = h.choose(h.utility(scores), cap=224, allowance=0.009).index
            elif k == "tile":
                choice = fold_blocks(g.vertices, lens, scores)
            else:
                choice = fold(g, lens, scores)
            row[k] = (time.perf_counter_ns() - now) * 1e-9
            decisions[k] = choice
        row["differences"] = len(set(decisions.values())) - 1
        assert row["differences"] == 0, (i, decisions)
        output.append(row)
        if (i + 1) % 24 == 0:
            print(i + 1, count, round(row["tile"], 4), round(row["screen"], 5), flush=True)
    table = pd.DataFrame(output)
    root = "article_folds_" + group
    if n:
        root += "_pilot"
    table.to_csv("results/" + root + "_raw.csv", index=False)
    lines = []
    for control in ["tile", "dense"]:
        if control not in table:
            continue
        x = table.dropna(subset=[control])
        b = x[control].to_numpy()
        v = x.screen.to_numpy()
        draw = rng.integers(len(x), size=(3000, len(x)))
        lo, hi = np.quantile(b[draw].sum(1) / v[draw].sum(1), [0.025, 0.975])
        lines.append(
            dict(
                control=control,
                n=len(x),
                total=len(table),
                paths=x.paths.sum(),
                max_paths=x.paths.max(),
                control_s=b.sum(),
                screen_s=v.sum(),
                ratio=b.sum() / v.sum(),
                lo=lo,
                hi=hi,
                differences=x.differences.sum(),
            )
        )
    write(root, lines)
    print(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["dev", "test"])
    p.add_argument("--n", type=int)
    args = p.parse_args()
    run(args.group, args.n)

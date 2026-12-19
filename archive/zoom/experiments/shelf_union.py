"""How much of a book has to be indexed after successive distinct questions?"""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.demand import coverage
from src.price_path import quantize
from src.price_rounds import execute
from src.whole_rank import intercept

from .common import write
from .guide_language import CHOICE, panel
from .hop_data import titles
from .price_access import conditional
from .volume_data import full


def one(j, k, cfg):
    d = panel(j)
    x = full(j)
    n = len(x["questions"])
    cost = quantize(np.log([len(p.split()) for p in x["docs"]]))
    low, high, truth, seen = conditional(d, cfg["learner"], float(cfg["preferred"][1:]))
    cheap = intercept(d["base"])
    ids = np.argsort(-cheap, axis=1, kind="stable")[:, :96]
    prefix = seen.copy()
    np.put_along_axis(prefix, ids, True, axis=1)
    masks = {"guides": seen, "prefix_96": prefix, "all": np.ones_like(seen)}
    for mode, extra in (("none", 0), ("refund", 25), ("fixed", 64)):
        rows = []
        for i in range(n):
            task = execute(
                low[i],
                high[i],
                cost,
                k,
                seen[i],
                d["sizes"],
                cheap[i],
                lambda idx, i=i: truth[i, idx],
                mode,
                extra,
            )
            rows.append(task.paid)
        masks[f"{mode}_{extra}"] = np.stack(rows)
    for name in ("refund_25", "fixed_64"):
        assert not (masks["none_0"] & ~masks[name]).any()
    for name, mask in masks.items():
        for row in coverage(mask, d["sizes"]):
            yield dict(book=j, n=n, distinct=len(set(x["questions"])), k=k, policy=name, **row)


def run(part):
    t = time.perf_counter()
    cfg = json.loads(CHOICE.read_text())
    rows = []
    for j in titles(part):
        for k in (8, 32):
            rows.extend(one(j, k, cfg))
        print(j, len(rows), round(time.perf_counter() - t, 1), flush=True)
    name = f"shelf_union_{part}"
    write(name + "_books", rows)
    panel = pd.DataFrame(rows)
    out = []
    for (k, policy, at), data in panel.groupby(["k", "policy", "at"]):
        out.append(
            dict(
                k=k,
                policy=policy,
                at=at,
                books=len(data),
                requests=data.requests.sum(),
                paragraphs=data.paragraphs.sum(),
                built=data.built.sum(),
                paid=data.paid.sum(),
                total=data.total.sum(),
                fraction=data.paid.sum() / data.total.sum(),
                expected=np.average(data.expected, weights=data.total),
                mean=data.fraction.mean(),
                uniform=data.expected.mean(),
                possible=(data.paid * 2 <= data.total).sum(),
                seen=data.scores.sum(),
                share=data.scores.sum() / (data.total * data.requests).sum(),
                reuse=data.scores.sum() / data.paid.sum(),
            )
        )
    write(name, out)
    assert (RESULTS / f"{name}.csv").exists()


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(arg)

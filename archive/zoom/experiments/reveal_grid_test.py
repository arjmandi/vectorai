"""Give a standard mesh a validation-chosen width and an order-preserving refinement."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.data import OUT
from src.reveal_grid import corrected
from src.reveal_view import changed

from .common import write
from .reveal_timing import sufficient
from .session_data import build

PRICES = (1e-4, 1e-5, 1e-6, 1e-7)
SIZES = (
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    256,
    320,
    384,
    448,
    512,
    576,
    640,
    704,
    768,
    896,
    1024,
)
SELECT = OUT / "reveal-grid.json"


def evaluate(s, v, exact):
    gap = (exact.utility - v.utility) / len(s.site)
    assert gap >= -1e-9 and abs(s.value(v.release) - v.utility) <= 1e-9 * len(s.site)
    return max(0.0, gap), int(changed(v, exact) != 0)


def tune():
    docs = [s for _, s in build("dev")]
    oracle = [s.solve() for s in docs]
    out = {}
    rows = []
    for k in SIZES:
        grid = docs[0].refine(k)
        stats = []
        for s, w in zip(docs, oracle, strict=True):
            polished, num, base = corrected(s, grid)
            cost, delta = evaluate(s, polished, w)
            stats.append(((w.utility - base) / len(s.site), cost, num, delta))
        tab = np.array(stats)
        rows.append(
            dict(
                resolution=k,
                nodes=len(grid),
                max_grid=tab[:, 0].max(),
                max_corrected=tab[:, 1].max(),
                mean_grid=tab[:, 0].mean(),
                mean_corrected=tab[:, 1].mean(),
                changes=int(tab[:, 3].sum()),
            )
        )
        print(k, *tab.max(0), flush=True)
        for j, method in enumerate(["grid", "refined"]):
            for eps in PRICES:
                if tab[:, j].max() <= eps:
                    out.setdefault(f"{method}_{eps}", k)
        if len(out) == 2 * len(PRICES):
            break
    write("reveal_grid_dev", rows)
    if len(out) != 2 * len(PRICES):
        raise ArithmeticError("Increase development candidate sizes")
    SELECT.write_text(json.dumps(out, indent=2) + "\n")


def test():
    data = [s for _, s in build("test")]
    chosen = json.loads(SELECT.read_bytes())
    rng = np.random.default_rng(76310)
    blocks = np.array_split(rng.permutation(len(data)), 75)
    modes = ["exact", "sufficient", "grid_8", "refined_8"]
    for key, k in chosen.items():
        name = key.split("_")[0] + "_" + str(k)
        if name not in modes:
            modes.append(name)
    grids = {k: data[0].refine(k) for k in SIZES}

    def solve(s, name):
        if name == "exact":
            return s.solve()
        if name == "sufficient":
            return s.grid(sufficient(s, 1e-6))
        method, label = name.split("_")
        grid = grids[int(label)]
        return s.grid(grid) if method == "grid" else corrected(s, grid)[0]

    for key in modes:
        solve(data[0], key)
    each = []
    times = []
    for j, sel in enumerate(blocks):
        records = [data[i] for i in sel]
        cache = {}
        for rep in range(3):
            for order, name in enumerate(rng.permutation(modes).tolist()):
                tick = time.perf_counter()
                values = [solve(s, name) for s in records]
                times.append(
                    dict(
                        block=j,
                        rep=rep,
                        method=name,
                        order=order,
                        seconds=time.perf_counter() - tick,
                    )
                )
                if rep == 0:
                    cache[name] = values
        for key in modes:
            for i, s, v, w in zip(sel, records, cache[key], cache["exact"], strict=True):
                gap, delta = evaluate(s, v, w)
                each.append(
                    dict(index=i, n=len(s.site), block=j, method=key, gap=gap, changed=delta)
                )
        if j % 5 == 0:
            print(j, round(sum(x["seconds"] for x in times), 2), flush=True)
    write("reveal_grid_test_rows", each)
    write("reveal_grid_test_blocks", times)
    val = pd.DataFrame(times).groupby(["block", "method"]).seconds.median().unstack()
    df = pd.DataFrame(each)
    w = rng.multinomial(len(val), np.full(len(val), 1 / len(val)), size=5000)
    out = []
    for key in modes:
        hits = df[df.method == key]
        b = (w @ val[key].values) / (w @ val["exact"].values)
        lo, hi = np.quantile(b, [0.025, 0.975])
        out.append(
            dict(
                method=key,
                seconds=val[key].sum(),
                ratio=val[key].sum() / val["exact"].sum(),
                low=lo,
                high=hi,
                changed=hits.changed.sum(),
                mean=hits.gap.mean(),
                maximum=hits.gap.max(),
                **{f"failed_{eps}": (hits.gap > eps).sum() for eps in PRICES},
            )
        )
    write("reveal_grid_test", out)
    print(pd.DataFrame(out).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["tune", "test"])
    a = p.parse_args()
    (test if a.task == "test" else tune)()

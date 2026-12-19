"""Backend checks for packed causal evaluation. No reference or split labels enter."""

from dataclasses import replace

import mlx.core as mx
import numpy as np

from .petal import blocks, check
from .petal_compare import deviations
from .petal_device import forward, prepare, run


def perturb(net, v, table, cap):
    rows = []
    for j, d in blocks(v, cap):
        if len(d.leaves) < 2:
            continue
        base = forward(net, d, table)
        mx.eval(base)
        for side in sorted({0, len(d.leaves) // 2, len(d.leaves) - 1}):
            k = d.leaves[side]
            ids = d.ids.copy()
            other = ~d.mask[k]
            ids[other] = (ids[other] + 35771) % 151643
            pair = replace(d, ids=ids)
            changed = forward(net, pair, table)
            mx.eval(changed)
            e = np.abs(np.asarray(changed) - np.asarray(base))
            rows.append(
                dict(
                    start=j,
                    leaf=side,
                    block=len(d.ids),
                    masked=int(other.sum()),
                    protected=float(e[side].max()),
                    moved=float(e.max()),
                    different=int((e[side] != 0).sum()),
                )
            )
        if len(rows) >= 9:
            break
    check(rows and all(v["different"] == 0 for v in rows))
    return rows


def numerical(net, labels, v, caps):
    check(len(v) > 3 and min(caps) > 0)
    table = prepare(net, labels)
    run(net, v[:3], table, caps[0])
    mx.reset_peak_memory()
    r, s = run(net, v, table, caps[0], "separate")
    rows = [dict(method="separate", cap=1, **s, maximum=mx.get_peak_memory(), **deviations(r, r))]
    for how, cap in [("pad", caps[-1]), *[("tree", k) for k in caps], ("reverse", caps[-1])]:
        mx.reset_peak_memory()
        x = v[::-1] if how == "reverse" else v
        z, c = run(net, x, table, cap, how if how != "reverse" else "tree")
        if how == "reverse":
            z = z[::-1]
        rows.append(
            dict(method=how, cap=cap, **c, maximum=mx.get_peak_memory(), **deviations(r, z))
        )
        print(
            how,
            cap,
            c["physical"],
            round(c["elapsed"], 2),
            rows[-1]["changed"],
            round(rows[-1]["max_margin"], 5),
            flush=True,
        )
    return rows, perturb(net, v, table, caps[-1])

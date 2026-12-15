"""Does equalizing directed edge masses compute the fully consistent law?"""

import json
from time import perf_counter as clock

import numpy as np

from src.pivot_law import balance, geometric, prepare

from .common import write
from .pivot_choice import PLAN, material

TIMES = (0, 1, 2, 4, 8, 16, 32)


def compare(x, source, ref):
    rank = np.argsort(-source, axis=1, kind="stable")
    goal = np.argsort(-ref, axis=1, kind="stable")
    for t in (8, 32):
        x[f"sets{t}"] = int(
            np.sum((np.sort(rank[:, :t], axis=1) != np.sort(goal[:, :t], axis=1)).any(1))
        )
    x["tv_total"] = float(np.abs(source - ref).sum() * 0.5)
    x["tv_max"] = float(np.max(np.abs(source - ref).sum(1) * 0.5))


def run():
    data = material("test")
    choice = json.loads(PLAN.read_bytes())["chosen"]
    rows = []
    for lo in range(0, len(data["prior"]), 32):
        u = slice(lo, lo + 32)
        x = data["prior"][u, :128]
        y = data[choice["mode"]][u]
        a = data["shape"][u]
        w, v = prepare(x, y, choice["gain"], choice["power"])
        solo = w / w.sum(1, keepdims=True)
        agg = np.repeat((solo * a[:, :1])[:, None, :], len(TIMES), axis=1)
        exact = solo * a[:, :1]
        conditional = exact.copy()
        for r in range(2, 5):
            t = clock()
            b = balance(w, v, r, TIMES)
            price = clock() - t
            t = clock()
            g = geometric(b.coef, v, r)
            charge = clock() - t
            limit = g.sum(1)
            ref = g / limit[:, None]
            agg += a[:, None, r - 1 : r] * b.law
            conditional += a[:, r - 1 : r] * ref
            exact += a[:, r - 1 : r] * g
            for i, steps in enumerate(TIMES):
                z, delta, h = b.trace[:, i].T
                assert (limit <= z + 1e-10).all()
                row = dict(
                    offset=lo,
                    n=len(w),
                    size=r,
                    step=steps,
                    z=z.sum(),
                    target=limit.sum(),
                    imbalance=delta.sum(),
                    error=h.sum(),
                    time=price,
                    clique=charge,
                )
                compare(row, b.law[:, i], ref)
                rows.append(row)
        exact /= exact.sum(1, keepdims=True)
        conditional /= conditional.sum(1, keepdims=True)
        for tag, ref in ((0, exact), (1, conditional)):
            for i, steps in enumerate(TIMES):
                p = agg[:, i]
                row = dict(
                    offset=lo,
                    n=len(w),
                    size=tag,
                    step=steps,
                    z=0.0,
                    target=0.0,
                    imbalance=0.0,
                    error=0.0,
                    time=0.0,
                    clique=0.0,
                )
                compare(row, p / p.sum(1, keepdims=True), ref)
                rows.append(row)
        print(lo, len(w), flush=True)
    write("pivot_dynamics", rows)


if __name__ == "__main__":
    run()

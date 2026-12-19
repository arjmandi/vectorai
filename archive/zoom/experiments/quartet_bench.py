"""Price complete quartet ranking and exact retirement on identical paired potentials."""

import json
import sys
from itertools import product
from math import comb
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.native import extension
from src.pivot_law import affinity, balance, geometric, prepare
from src.quartet import POLICIES, solve

from .common import write
from .pivot_choice import PLAN, material
from .pivot_fit import SAVE

STAGE = SAVE / "quartets.json"
DEPTHS = (8, 32)
PERIOD = (1, 4, 12)


def comparison(x, z, gain, power):
    u = x.astype("d")
    a = power * (u[:, :, None] + u[:, None, :] + gain * (z.astype("d") - u[:, None, :]))
    i = np.arange(x.shape[1])
    a[:, i, i] = -np.inf
    shift = a.max((1, 2), keepdims=True)
    return np.exp(a - shift).sum(axis=1)


def active(x, z, p, gain, power):
    w, v = prepare(x, z, gain, power)
    base = p[:, :1] * w / w.sum(axis=1, keepdims=True)
    for r in (2, 3):
        a = balance(w, v, r)
        base += p[:, r - 1 : r] * geometric(a.coef, v, r)
    c = balance(w, v, 4).coef
    h = affinity(c, v, 4)
    return h, base, p[:, 3]


def values(h, base, p):
    return base + p[:, None] * extension("pivot_law").clique(h, 4)


def order(y):
    return np.argsort(-y, axis=1, kind="stable")[:, :32]


def difference(idx, ref):
    return {
        f"changes{k}": int(
            np.sum((np.sort(idx[:, :k], axis=1) != np.sort(ref[:, :k], axis=1)).any(1))
        )
        for k in DEPTHS
    }


def paid(h, b, c, method):
    if method == "dense":
        v = values(h, b, c)
        ids = order(v)
        return ids, None, v
    name, period, bound = method.split("_")
    a = solve(h, b, c, DEPTHS, name, int(period), bound == "tight")
    return order(a.lower), a, a.lower


def bench(part, width, methods):
    cfg = json.loads(PLAN.read_bytes())["chosen"]
    gain, power = cfg["gain"], cfg["power"]
    data = material(part, width)
    x = data["prior"][:, :width]
    z = data[cfg["mode"]]
    p = data["shape"].astype("d")
    rng = np.random.default_rng(4118100 + width)
    for lo in range(0, len(x), 32):
        u = slice(lo, lo + 32)
        t = clock()
        a = order(comparison(x[u], z[u], gain, power))
        dt = clock() - t
        t = clock()
        h, b, c = active(x[u], z[u], p[u], gain, power)
        setup = clock() - t
        n = len(b)
        if lo == 0:
            paid(h[:1], b[:1], c[:1], methods[0])
        store = {}
        for i, k in enumerate(rng.permutation([*methods, "dense"]).tolist()):
            t = clock()
            out = paid(h, b, c, k)
            store[k] = out, clock() - t, i
        (target, _, full), _, _ = store["dense"]
        for k, ((answer, res, score), price, place) in store.items():
            total = n * comb(width, 4)
            bill = total if res is None else int(res.groups.sum())
            compare = difference(answer, target)
            if any(compare.values()):
                raise ArithmeticError((lo, width, k, compare))
            if res is not None:
                if not (
                    (full >= res.lower - 2.0e-10).all() and (full <= res.upper + 2.0e-10).all()
                ):
                    raise ArithmeticError("Quartet sum outside envelope")
            yield dict(
                width=width,
                offset=lo,
                position=place,
                n=n,
                method=k,
                preparation=setup,
                seconds=price,
                whole=setup + price,
                pair=dt,
                groups=bill,
                possible=total,
                opened=n * (width - 3) if res is None else res.rows.sum(),
                checks=0 if res is None else res.checks.sum(),
                fallback=0 if res is None else res.fallback.sum(),
                outside=0
                if res is None
                else ((full > res.upper + 1e-12) | (full < score - 1e-12)).sum(),
                **compare,
                **{"pair_" + k: v for k, v in difference(a, target).items()},
            )
        print(part, width, lo, n, round(setup, 4), flush=True)


def evaluate(part):
    if part == "val":
        methods = [
            f"{k}_{n}_{bound}" for k, n, bound in product(POLICIES, PERIOD, ("tight", "loose"))
        ]
        widths = (128,)
    else:
        chosen = json.loads(STAGE.read_bytes())
        methods = list(
            dict.fromkeys([chosen["winner"], chosen["first"], chosen["rival"], chosen["mass"]])
        )
        widths = (32, 64, 128)
    extension("quartet")
    extension("pivot_law")
    rows = []
    for width in widths:
        rows.extend(bench(part, width, methods))
        write("quartet_" + part + "_blocks", rows)
    x = pd.DataFrame(rows)
    ordered = (
        x.drop(columns=["position", "offset"]).groupby(["width", "method"]).sum().reset_index()
    )
    ordered["fraction"] = ordered.groups / ordered.possible
    write("quartet_" + part, ordered.to_dict("records"))
    if part == "val":
        ranked = ordered.sort_values("seconds")
        names = [k for k in ranked.method if k != "dense"]
        plan = {"winner": names[0]}
        for k in POLICIES:
            plan[k] = next(q for q in names if q.startswith(k + "_"))
        STAGE.write_text(json.dumps(plan, indent=2) + "\n")
        print(plan, flush=True)
    rng = np.random.default_rng(7197349)
    contrasts = []
    for width in widths:
        subset = x[x.width == width]
        n = subset.offset.nunique()
        weights = rng.multinomial(n, np.full(n, 1 / n), 5000)
        base = subset[subset.method == "dense"].sort_values("offset")
        for method in methods:
            a = subset[subset.method == method].sort_values("offset")
            for tag, key in (("kernel", "seconds"), ("complete", "whole"), ("pair", "pair")):
                t = a["whole" if key == "pair" else key].to_numpy()
                u = base[key].to_numpy()
                ratio = (weights @ u) / (weights @ t)
                lo, hi = np.quantile(ratio, [0.025, 0.975])
                contrasts.append(
                    dict(
                        width=width,
                        method=method,
                        metric=tag,
                        time=t.sum(),
                        other=u.sum(),
                        speed=u.sum() / t.sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
    write("quartet_" + part + "_ratio", contrasts)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        evaluate(job)

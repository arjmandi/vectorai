"""A matched comparison of exact integration, two points and a learned field."""

import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.brush import Artist
from src.data import RESULTS
from src.flip_price import crossing
from src.native import extension
from src.review_gradient import diagonal, evaluate

from .access_eval import load
from .brush_labels import CACHE, DEST
from .common import write
from .forum_cases import Grade, Input
from .forum_index import TEST
from .gradient_mesh import purchase

ORDER = ("gauss16", "field", "crossing", "gauss2")


def rotate(k, j):
    q = j % len(k)
    x = list(k[q:]) + list(k[:q])
    return x[::-1] if (j // len(x)) % 2 else x


def jobs(p, a, b, net):
    return dict(
        gauss16=lambda: diagonal(p, a, b),
        gauss2=lambda: diagonal(p, a, b, 2),
        crossing=lambda: crossing(p, a, b),
        field=lambda: net.draw(p).integral(),
    )


def init():
    t = clock()
    net, roles = load()
    t1 = clock()
    extension("flip_price")
    t2 = clock()
    extension("review_gradient")
    t3 = clock()
    art = Artist.load("field", DEST / "field.npz")
    t4 = clock()
    a, b = net.off[0], net.on[0]
    for code, run in jobs(np.ones((2, 33)) / 33, a, b, art).items():
        if not np.isfinite(run()).all():
            raise ArithmeticError(code)
    write(
        "flip_setup", [dict(prior_s=t1 - t, crossing_s=t2 - t1, sweep_s=t3 - t2, network_s=t4 - t3)]
    )
    return net, roles["gradient"], art


def grade(part):
    net, policy, art = init()
    a, b = net.off[0], net.on[0]
    rows = []
    timings = []
    names = TEST[:1] if part == "pilot" else (*TEST, "ordinary", "adverse", "fresh", "difficult")
    for j, name in enumerate(names):
        with np.load(CACHE / f"{name}.npz") as f:
            p = f["p"]
            y = f["y"]
            v = f["v"]
        real = name in TEST
        if part == "pilot":
            p, y, v = p[:50], y[:50], v[:50]
            real = False
        if real:
            x = Input.read(name)
            g = Grade.read(x, release_test=True)
            stage = net.stage(x.ids, x.positions, x.bcost)
            np.testing.assert_allclose(stage.p, p, rtol=0.0, atol=1e-13)
            paid, rank = purchase(stage, x, policy, y)
        costs = {}
        values = {}
        ops = jobs(p, a, b, art)
        for k in rotate(ORDER, j):
            t = clock()
            values[k] = ops[k]()
            costs[k] = clock() - t
        for k, z in values.items():
            err = np.abs(z - y)
            gap = abs(z.sum(-1) - (v[:, -1] - v[:, 0]))
            r = dict(
                name=name,
                panel="forums" if real else name,
                method=k,
                n=len(p),
                seconds=costs[k],
                mae=err.mean(),
                maximum=err.max(),
                eff_max=gap.max(),
                eff_mae=gap.mean(),
                top_changes=(z.argmax(1) != y.argmax(1)).sum(),
            )
            if k in ("gauss16", "crossing") and (err.max() > 1e-10 or gap.max() > 1e-10):
                raise ArithmeticError(r)
            if real:
                new, order = purchase(stage, x, policy, z)
                score = g.evaluate(order[:, None, :])[:, 0, 0]
                r.update(
                    changes=(new != paid).any(1).sum(),
                    winners=(order[:, 0] != rank[:, 0]).sum(),
                    order=(order != rank).any(1).sum(),
                    ndcg10=score.mean(),
                    tokens=(new * stage.fee).sum(),
                    calls=new.sum(),
                )
            else:
                r.update(
                    dict.fromkeys(
                        ["changes", "winners", "order", "ndcg10", "tokens", "calls"], np.nan
                    )
                )
            rows.append(r)
        if real or part == "pilot":
            sub = jobs(p[:50], a, b, art)
            for rep in range(4):
                for k in rotate(ORDER, j + rep):
                    t = clock()
                    z = sub[k]()
                    elapsed = clock() - t
                    np.testing.assert_allclose(z, values[k][:50], atol=1e-7, rtol=1e-6)
                    timings.append(
                        dict(
                            name=name,
                            method=k,
                            rep=rep,
                            n=len(z),
                            seconds=elapsed,
                            checksum=z.sum(),
                        )
                    )
        print(
            name,
            len(p),
            round(costs["gauss16"] / costs["crossing"], 2),
            round(costs["crossing"] / costs["field"], 2),
            abs(values["crossing"] - y).max(),
            flush=True,
        )
        write(f"flip_{part}_tasks", rows)
        write(f"flip_{part}_timing", timings)
    if part == "test":
        aggregate()


def aggregate():
    df = pd.read_csv(RESULTS / "flip_test_tasks.csv")
    f = df.query("panel=='forums'")
    t = pd.read_csv(RESULTS / "flip_test_timing.csv")
    small = t.groupby(["name", "method"]).seconds.median().unstack()
    time = f.pivot(index="name", columns="method", values="seconds")
    assert len(time) == len(TEST) and len(df) == (len(TEST) + 4) * len(ORDER)
    w = np.random.default_rng(2719).multinomial(
        len(time), np.full(len(time), 1 / len(time)), size=5000
    )
    rows = []
    diffs = []
    for k in ORDER:
        v = f[f.method == k]
        z = dict(
            method=k,
            n=v.n.sum(),
            seconds=v.seconds.sum(),
            subset=small[k].sum(),
            maximum=v.maximum.max(),
            eff_max=v.eff_max.max(),
            ndcg10=v.ndcg10.mean(),
        )
        for col in ("top_changes", "changes", "winners", "order", "tokens", "calls"):
            z[col] = v[col].sum()
        for col in ("mae", "eff_mae"):
            z[col] = np.average(v[col], weights=v.n)
        rows.append(z)
        for base in ORDER:
            if k == base:
                continue
            lo, hi = np.quantile((w @ time[base]) / (w @ time[k]), [0.025, 0.975])
            diffs.append(
                dict(
                    method=k,
                    base=base,
                    speed=time[base].sum() / time[k].sum(),
                    lo=lo,
                    hi=hi,
                    subset_speed=small[base].sum() / small[k].sum(),
                )
            )
    write("flip_test", rows)
    write("flip_test_diff", diffs)


def scale():
    gen = np.random.default_rng(919)
    rows = []
    with np.load(DEST.parent / "forum/access/prior.npz") as f:
        a, b = f["off"][0], f["on"][0]
    for m in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160):
        n = max(3, min(256, 4096 // m if m <= 32 else 40000 // m**2))
        p = gen.dirichlet(np.full(m + 1, 0.48), size=n)
        x = gen.uniform(size=m)
        ops = {
            "crossing": lambda p=p: crossing(p, a, b),
            "gauss": lambda p=p: diagonal(p, a, b),
            "site": lambda p=p, x=x: crossing(p, a, b, at=x),
            "sweep": lambda p=p, x=x: evaluate(p, a, b, x[None])[1][:, 0],
        }
        for k in ops:
            ops[k]()
        values = {}
        times = {k: [] for k in ops}
        for rep in range(3):
            for k in rotate(list(ops), rep):
                t = clock()
                values[k] = ops[k]()
                times[k].append(clock() - t)
        for kind, k, base in [("integral", "crossing", "gauss"), ("point", "site", "sweep")]:
            gap = abs(values[k] - values[base]).max()
            assert gap < 1e-10
            t0 = np.median(times[k])
            t1 = np.median(times[base])
            rows.append(
                dict(
                    width=m,
                    n=n,
                    kind=kind,
                    crossing=t0,
                    prior=t1,
                    ratio=t1 / t0,
                    largest=gap,
                    table_bytes=m**3 * 8,
                )
            )
        print(m, n, round(rows[-2]["ratio"], 2), round(rows[-1]["ratio"], 2), flush=True)
        write("flip_scale", rows)


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase in ("pilot", "test"):
        grade(phase)
    elif phase == "scale":
        scale()
    elif phase == "summarize":
        aggregate()
    else:
        raise ValueError(phase)

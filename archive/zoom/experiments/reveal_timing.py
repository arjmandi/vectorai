"""Timing from precomputed knots. This is the optimizer and traceback, not the book writer."""

import argparse
import time

import numpy as np
import pandas as pd

from src.reveal import Session
from src.reveal_view import changed

from .common import write
from .session_data import build

SIZES = (1, 2, 4, 8, 32, 128, 512, 2048)
STEPS = ("continuous", *map(str, SIZES), "guarantee")
TARGET = 1e-6


def sufficient(s, eps):
    """Minimize a relaxation of the shared-rounding bound and round subdivisions up."""
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("Check error target")
    coef = (
        sum(np.maximum(0, np.diff(v, axis=1)).sum(0) for v in (s.site, s.pair))
        * np.diff(s.knots)
        / 8
    )
    root = np.cbrt(coef)
    count = np.ceil(root * np.sqrt(root.sum() / (eps * len(s.site)))).astype(int).clip(min=1)
    return np.r_[
        np.concatenate(
            [
                np.linspace(a, b, n, endpoint=False)
                for a, b, n in zip(s.knots[:-1], s.knots[1:], count, strict=True)
            ]
        ),
        1.0,
    ]


def timed(records, repeat, seed):
    rng = np.random.default_rng(seed)
    rows = []
    measurements = []
    blocks = np.array_split(rng.permutation(len(records)), max(1, len(records) // 12))
    h = {str(p): records[0][1].refine(p) for p in SIZES}
    records[0][1].solve()
    records[0][1].grid(h["4"])
    for j, block in enumerate(blocks):
        data = [records[i][1] for i in block]
        results = {}
        for rep in range(repeat):
            for rank, key in enumerate(rng.permutation(STEPS).tolist()):
                tick = time.perf_counter()
                if key == "continuous":
                    answers = [s.solve() for s in data]
                elif key == "guarantee":
                    answers = [s.grid(sufficient(s, TARGET)) for s in data]
                else:
                    answers = [s.grid(h[key]) for s in data]
                elapsed = time.perf_counter() - tick
                measurements.append(
                    dict(block=j, repeat=rep, order=rank, method=key, n=len(block), seconds=elapsed)
                )
                if rep == 0:
                    results[key] = answers
        for key in STEPS:
            for i, s, r, y in zip(block, data, results[key], results["continuous"], strict=True):
                gap = (y.utility - r.utility) / len(s.site)
                if key == "continuous":
                    error = nodes = 0
                else:
                    grid = sufficient(s, TARGET) if key == "guarantee" else h[key]
                    nodes = len(grid)
                    error = s.bound(grid) / len(s.site)
                residual = abs(s.value(r.release) - r.utility) / len(s.site)
                if not -1e-9 <= gap <= error + 1e-9 or residual > 1e-9:
                    raise ArithmeticError("Quality or upper bound violation")
                if key == "guarantee" and error > TARGET + 1e-12:
                    raise ArithmeticError("Invalid sufficient grid")
                edits = changed(r, y)
                rows.append(
                    dict(
                        row=i,
                        block=j,
                        method=key,
                        words=len(s.site),
                        nodes=nodes,
                        gap=max(0.0, gap),
                        bound=error,
                        residual=residual,
                        fail=int(gap > TARGET),
                        fine=int(gap > 1e-8),
                        changed=int(edits > 0),
                        unmatched=edits,
                        release_error=abs(y.release - r.release).mean(),
                    )
                )
        if j % 5 == 0:
            print(
                "groups",
                j,
                len(blocks),
                round(sum(r["seconds"] for r in measurements), 3),
                flush=True,
            )
    return rows, measurements


def aggregate(tag, rows, measurements):
    write(tag + "_rows", rows)
    write(tag + "_blocks", measurements)
    x = pd.DataFrame(rows)
    m = pd.DataFrame(measurements)
    cost = m.groupby(["method", "block"]).seconds.median().unstack().loc[list(STEPS)]
    rng = np.random.default_rng(9987)
    w = rng.multinomial(cost.shape[1], np.ones(cost.shape[1]) / cost.shape[1], size=5000)
    seconds = cost.sum(1)
    result = []
    for key in STEPS:
        a = x[x.method == key]
        ratio = (w @ cost.loc[key].values) / (w @ cost.loc["continuous"].values)
        lo, hi = np.quantile(ratio, [0.025, 0.975])
        result.append(
            dict(
                method=key,
                rows=len(a),
                words=a.words.sum(),
                seconds=seconds[key],
                speed=seconds[key] / seconds["continuous"],
                lo=lo,
                hi=hi,
                nodes=a.nodes.mean(),
                gap=a.gap.mean(),
                maximum=a.gap.max(),
                bound=a.bound.max(),
                residual=a.residual.max(),
                fail=a.fail.sum(),
                fine=a.fine.sum(),
                changed=a.changed.sum(),
                edits=a.unmatched.mean(),
                release=a.release_error.mean(),
            )
        )
    write(tag, result)
    print(
        pd.DataFrame(result)[
            ["method", "seconds", "speed", "gap", "fail", "fine", "changed"]
        ].to_string(index=False),
        flush=True,
    )


def run(part, count=0, repeat=3):
    data = build(part)
    if count:
        data = data[:count]
    rows, cost = timed(data, repeat, 4217)
    if count:
        print(len(rows), len(cost), flush=True)
    else:
        aggregate("reveal_time_" + part, rows, cost)


def stress():
    results = []
    for case in ["learning", "signed", "tied", "flat", "opposite"]:
        sizes = (
            [128, 1024, 8192, 65536, 262144, 1048576]
            if case == "learning"
            else [128, 1024, 8192, 65536]
        )
        for n in sizes:
            rng = np.random.default_rng(24680)
            u = rng.normal(size=(n, 4))
            v = rng.exponential(0.5, (n - 1, 4))
            u[:, 0] = -1
            u[:, -1] = 1
            v[:, 0] = v[:, -1] = 0
            if case == "signed":
                u = rng.normal(size=u.shape)
                v = rng.normal(size=v.shape)
            if case == "flat":
                u[:] = 0
                v[:] = 0
            if case == "opposite":
                u[:, 1] = np.linspace(-2, 2, n)
                u[:, 2] = -u[:, 1]
                v[:, 1:3] = 0.005
            r, left = rng.random((2, n - 1)) < 0.24
            if case == "tied":
                r[:] = left[:] = True
            s = Session(np.linspace(0, 1, 4), u, v, r, left)
            grid = s.refine(8)
            start = time.perf_counter()
            a = s.solve()
            elapsed = time.perf_counter() - start
            start = time.perf_counter()
            b = s.grid(grid)
            grid_time = time.perf_counter() - start
            gap = (a.utility - b.utility) / n
            error = abs(a.utility - s.value(a.release)) / n
            assert -1e-8 <= gap <= s.bound(grid) / n + 1e-8 and error < 1e-8
            result = dict(
                case=case,
                n=n,
                seconds=elapsed,
                grid_seconds=grid_time,
                states=a.segments / n,
                max_arcs=a.peak,
                history_bytes=16 * a.cells,
                mark=n * 8,
                gap=gap,
                residual=error,
            )
            print(result, flush=True)
            results.append(result)
            del u, v, s, a, b
    write("reveal_stress", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test", "stress"))
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if a.part == "stress":
        stress()
    else:
        run(a.part, a.count, a.repeat)

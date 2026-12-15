"""Stress, memory and elapsed-time study of bounded-error dynamic programming."""

import argparse
import time

import numpy as np
import pandas as pd

from src.reveal import Session
from src.reveal_bounds import contract
from src.reveal_view import changed

from .common import write
from .session_data import build

CORE = ("exact", "grid", "limited", "tight", "both")
EXTRA = ("shift", "box", "reverse")
PRICES = {"limited": 1e-8, "tight": 1e-12, "both": 1e-8}


def make(kind, n):
    rng = np.random.default_rng(24680)
    u = rng.normal(size=(n, 4))
    g = rng.exponential(0.5, (n - 1, 4))
    u[:, 0] = -1
    u[:, -1] = 1
    g[:, 0] = g[:, -1] = 0
    k = np.linspace(0, 1, 4)
    if kind != "learning":
        u[:, 1] = np.linspace(-2, 2, n)
        if kind == "smooth":
            u[:, 1] = 2 * np.sin(np.linspace(-4, 6, n))
        if kind == "asymmetric":
            k = np.array([0.0, 0.19, 0.64, 1.0])
        u[:, 2] = -u[:, 1]
        g[:, 1:3] = 0.005
    r, left = rng.random((2, n - 1)) < 0.24
    return Session(k, u, g, r, left)


def compare(s, methods, case, identifier, rep, rng):
    x = Session(s.knots, s.site[::-1], s.pair[::-1], s.left[::-1], s.right[::-1])
    out = []
    results = {}
    for sequence, name in enumerate(rng.permutation(methods).tolist()):
        t = time.perf_counter()
        if name == "grid":
            solution = s.grid(s.refine(8))
            low = high = 0.0
            history = 4 * len(s.site) * 25
        elif name == "exact":
            solution = s.solve()
            low = high = 0.0
            history = solution.cells * 16
        elif name == "reverse":
            solution = x.solve()
            solution.release = solution.release[::-1].copy()
            low = high = 0.0
            history = solution.cells * 16
        else:
            report = contract(
                s, PRICES.get(name, 0.0), after=24, divisions=8 if name in ("box", "both") else 0
            )
            solution = report.plan
            low, high = report.negative, report.positive
            history = solution.cells * 16
        elapsed = time.perf_counter() - t
        if name == "grid":
            high = s.bound(s.refine(8))
        actual = s.value(solution.release)
        n = len(s.site)
        if not solution.utility + low - 1e-9 * n <= actual <= solution.utility + high + 1e-9 * n:
            raise ArithmeticError("Residual outside budget")
        gap = (high - low) / n
        record = dict(
            case=case,
            identity=identifier,
            rep=rep,
            method=name,
            order=sequence,
            n=n,
            seconds=elapsed,
            history=history,
            bound=gap,
            estimate=solution.utility,
            actual=actual,
            upper=solution.utility + high,
            arcs=solution.segments / n,
            max_arcs=solution.peak,
        )
        results[name] = solution
        out.append(record)
    exact = results["exact"]
    for row in out:
        row["violation"] = (exact.utility - row["upper"]) / n
        row["gap"] = (exact.utility - row["actual"]) / n
        row["edits"] = changed(exact, results[row["method"]])
        assert row["violation"] < 1e-9 and row["gap"] >= -1e-9
        assert row["gap"] <= row["bound"] + 1e-9
    return out


def series(rows, tag):
    df = pd.DataFrame(rows)
    logs = []
    for name in sorted(set(df.case)):
        table = df[df.case == name]
        mix = table.groupby(["method", "rep", "identity"]).seconds.sum().unstack(0)
        if name == "book":
            mix = mix.groupby("identity").median()
        rng = np.random.default_rng(176)
        sample = rng.integers(len(mix), size=(4000, len(mix)))
        for method in mix:
            sub = table[table.method == method]
            w = mix["exact"].to_numpy()
            v = mix[method].to_numpy()
            trials = w[sample].sum(1) / v[sample].sum(1)
            lo, hi = np.quantile(trials, [0.025, 0.975])
            logs.append(
                dict(
                    case=name,
                    method=method,
                    records=sub.identity.nunique(),
                    repeats=sub.rep.nunique(),
                    seconds=v.sum() if name == "book" else v.mean(),
                    ratio=w.sum() / v.sum(),
                    lo=lo,
                    hi=hi,
                    history=int(sub.groupby("identity").history.max().sum()),
                    bound=sub.bound.max(),
                    error=sub.gap.abs().max(),
                    violation=sub.violation.max(),
                    edits=sub.groupby("identity").edits.max().sum(),
                    peak=sub.max_arcs.max(),
                )
            )
    write(tag + "_events", rows)
    write(tag, logs)
    print(
        pd.DataFrame(logs)[
            ["case", "method", "seconds", "ratio", "history", "bound", "error"]
        ].to_string(index=False),
        flush=True,
    )


def stress():
    rows = []
    rng = np.random.default_rng(6147)
    for kind in ("opposite", "learning", "smooth", "asymmetric"):
        sizes = [8192, 65536] if kind == "opposite" else [8192]
        if kind == "learning":
            sizes.append(1048576)
        for n in sizes:
            s = make(kind, n)
            methods = CORE + EXTRA if n < 10000 else CORE
            print("start", kind, n, flush=True)
            for i in range(7 if n < 100000 else 3):
                rows.extend(compare(s, methods, f"{kind}_{n}", 0, i, rng))
                print(i, round(sum(z["seconds"] for z in rows), 2), flush=True)
            del s
    series(rows, "reveal_bound_stress")


def book():
    rows = []
    rng = np.random.default_rng(6147)
    data = build("test")
    for x in range(3):
        for j in rng.permutation(len(data)):
            rows.extend(compare(data[j][1], CORE + EXTRA, "book", j, x, rng))
        print(x, len(rows), flush=True)
    series(rows, "reveal_bound_book")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["stress", "book"])
    a = p.parse_args()
    (stress if a.task == "stress" else book)()

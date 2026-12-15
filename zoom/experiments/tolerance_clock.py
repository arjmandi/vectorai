"""Clock the forecast-dependent part of the one-observation value equation."""

import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from src.native import extension
from src.tolerance import FIELDS, METHODS, prices, solve

from .bid_data import Review
from .bid_fit import Sensor
from .common import write
from .hop_data import titles
from .reread_times import interval

OLD = ("exact", "fractional", "repeat")
PLANS = (*METHODS, *OLD)
REFERENCE = "dominance"
CLOCK = time.perf_counter
PASSES = 3


def invoke(name, c, v, cap, m):
    if name in METHODS:
        return solve(c, v, cap, m, name)
    return extension("withhold").profile(c, v, cap, m, OLD.index(name)), {}


def timing(keys, c, v, cap, m, rng, n=PASSES):
    elapsed = {name: [] for name in keys}
    output = {}
    for _ in range(n):
        for name in rng.permutation(keys).tolist():
            begin = CLOCK()
            x, values = invoke(name, c, v, cap, m)
            elapsed[name].append(CLOCK() - begin)
            output[name] = (x, values)
    for name in keys:
        x, fields = output[name]
        stats = dict(
            seconds=np.median(elapsed[name]),
            fastest=min(elapsed[name]),
            slowest=max(elapsed[name]),
            **{k: fields[k].sum() if k in fields else np.nan for k in FIELDS},
            peak=fields["cells"].max() if fields else np.nan,
        )
        yield name, x, stats


def evaluate(j, d):
    planner = d.planner("feedback")
    ch = planner.signal
    p = expit(np.clip(d.prior, -24, 24))
    c, cap, m = d.words, planner.cap, planner.width
    rows = []
    for goal in ("mass", "complete"):
        value = p if goal == "mass" else -np.log1p(-p)
        rng = np.random.default_rng(12877 + j + 100 * int(goal == "complete"))
        ref = invoke("exact", c, value, cap, m)[0]
        prior = prices(ch, p, ref, goal)
        base = planner.purchase(prior, 4)
        for name, z, stats in timing(PLANS, c, value, cap, m, rng):
            gain = prices(ch, p, z, goal)
            diff = abs(z - ref).max()
            observed = planner.purchase(gain, 4)
            err = abs(gain - prior)
            if name != "fractional" and (diff > 1.0e-9 or err.max() > 1.0e-10):
                raise ArithmeticError("Inconsistent exact estimator")
            rows.append(
                dict(
                    book=j,
                    n=len(p),
                    purpose=goal,
                    method=name,
                    cap=cap,
                    addresses=p.shape[1],
                    eligible=m,
                    max_log=diff,
                    max_gain=err.max(),
                    l1_gain=err.sum(),
                    mask=int((base != observed).sum()),
                    changed=int((observed != base).any(1).sum()),
                    tokens=int(planner.fee[observed].sum()),
                    **stats,
                )
            )
    return rows


def summary(part, rows):
    data = pd.DataFrame(rows)
    totals = []
    delta = []
    for purpose, x in [
        ("mass", data[data.purpose == "mass"]),
        ("complete", data[data.purpose == "complete"]),
        ("both", data),
    ]:
        ref = x[x.method == REFERENCE].groupby("book").seconds.sum()
        for method, b in x.groupby("method"):
            run = b.groupby("book").seconds.sum()
            assert run.index.equals(ref.index)
            ratio, lo, hi = interval(ref, run, np.where(run.index == 37, 35, run.index), "factor")
            delta.append(
                dict(purpose=purpose, method=REFERENCE, other=method, factor=ratio, low=lo, high=hi)
            )
            n = b.n.sum()
            totals.append(
                dict(
                    purpose=purpose,
                    method=method,
                    problems=n,
                    pairs=32 * n,
                    max_log=b.max_log.max(),
                    max_gain=b.max_gain.max(),
                    l1_gain=b.l1_gain.sum() / (32 * n),
                    mask=b["mask"].sum(),
                    changed=b.changed.sum(),
                    seconds=run.sum(),
                    us=run.sum() / n * 1.0e6,
                    **{k: b[k].sum(min_count=1) / n for k in FIELDS},
                    peak=b.peak.max(),
                )
            )
    write("tolerance_" + part, totals)
    write(f"tolerance_{part}_diff", delta)
    table = pd.DataFrame(totals)
    show = table[table.purpose == "both"].sort_values("us")
    print(
        show[["method", "seconds", "us", "updates", "max_log", "max_gain", "changed"]].to_string(
            index=False
        ),
        flush=True,
    )


def stress():
    rows = []
    for label, n, m, cap in (
        ("tied", 512, 32, 1024),
        ("uniform", 512, 32, 1024),
        ("loose", 512, 32, 1024),
        ("small", 2048, 32, 128),
        ("library", 65536, 32, 1024),
        ("all", 4096, 4096, 1024),
        ("deep", 2048, 512, 8192),
    ):
        rng = np.random.default_rng(7712 + n + m)
        c = rng.integers(1, 181, (1, n), dtype="i")
        v = rng.exponential(size=c.shape)
        if label == "tied":
            v = c * (1.0 + rng.normal(size=c.shape) * 1.0e-14)
        if label == "uniform":
            c[:] = 32
        if label == "loose":
            c[:] = 1
        if label == "library":
            v *= np.linspace(1.0, 0.05, n) ** 2
        keys = list(METHODS)
        if n > 2048:
            keys.remove("separate")
        if m > 64:
            for k in ("common", "intersection", "compact"):
                keys.remove(k)
        keys.append("fractional")
        if n <= 2048 and m <= 64:
            keys.extend(["exact", "repeat"])
        ref = invoke("recursive", c, v, cap, m)[0]
        for name, x, meta in timing(keys, c, v, cap, m, rng):
            error = abs(x - ref).max()
            if name != "fractional":
                np.testing.assert_allclose(x, ref, atol=1.0e-9, rtol=1.0e-10)
            rows.append(
                dict(case=label, addresses=n, m=m, cap=cap, method=name, maximum=error, **meta)
            )
        print(label, len(rows), flush=True)
    write("tolerance_stress", rows)


def run(part):
    extension("withhold")
    extension("tolerance")
    if part == "stress":
        return stress()
    if part not in ["pilot", "test", "val"]:
        raise ValueError("Check panel")
    net = Sensor("full")
    stats = []
    begin = CLOCK()
    for j in [16] if part == "pilot" else titles(part):
        new = evaluate(j, Review(j, net))
        stats += new
        print(j, len(stats), round(CLOCK() - begin, 3), flush=True)
    write(f"tolerance_{part}_books", stats)
    summary(part, stats)


if __name__ == "__main__":
    run(sys.argv[1])

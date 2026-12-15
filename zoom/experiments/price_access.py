"""Replay continuous and sampled requests against actual hidden scores from two novel readers."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.price_path import Inspector, quantize, winners
from src.whole_rank import box, intercept

from .common import write
from .guide_language import CHOICE
from .guide_language import panel as guided
from .hop_data import titles
from .volume_data import full
from .whole_language import BEST, panel, required

GRIDS = (0, 1, 2, 4, 16, 64, 256)


def conditional(d, learner, cap):
    low, high = box(d["base"], cap)
    truth = np.clip(intercept(d[learner]), low, high)
    disclosed = np.zeros_like(low, bool)
    if "anchors" in d:
        np.put_along_axis(disclosed, d["anchors"], True, axis=1)
        low[disclosed] = high[disclosed] = truth[disclosed]
    return low, high, truth, disclosed


def solve(low, high, truth, cost, k, grid, prepaid):
    asked = prepaid.copy()

    def access(ids):
        if asked[ids].any():
            raise ValueError("Re-reading a known response")
        asked[ids] = True
        return truth[ids]

    start = time.perf_counter_ns()
    solver = Inspector(low, high, cost, k, grid)
    plan = solver.finish(access)
    micros = (time.perf_counter_ns() - start) / 1000.0
    exhaustive = winners(truth, cost, k, grid)
    if not (
        np.array_equal(plan.ids, exhaustive) and np.array_equal(plan.scores, truth[exhaustive])
    ):
        raise AssertionError("Wrong scores or addresses")
    return asked, plan, micros, solver.trace


def run_case(low, high, truth, cost, k, prepaid, prices, priority):
    for grid in GRIDS:
        asked, plan, elapsed, trace = solve(low, high, truth, cost, k, grid, prepaid)
        if not grid:
            certified = asked
            union = plan.ids
            prefix = int(priority[asked & ~prepaid].max(initial=0))
        else:
            assert not (asked & ~certified).any()
            assert np.isin(plan.ids, union).all()
        if grid == 1:
            cheap = low == high
            subset = prepaid.copy()
            for u in (truth, truth - cost):
                idx = np.argsort(-u, kind="stable")[:k]
                h = high if u is truth else high - cost
                mask = required(idx[None, :], u[None, :], h[None, :], cheap[None, :], k)
                subset |= mask[0]
            assert np.array_equal(asked, subset)
        yield dict(
            grid=grid,
            checks=asked.sum(),
            tokens=prices[asked].sum(),
            paid_guide=prepaid.sum(),
            available=prices.sum(),
            possible=len(asked),
            rounds=len(trace) - 1 + int(prepaid.any()),
            unique=len(plan.ids),
            missed=len(union) - len(plan.ids),
            changes=int(len(union) != len(plan.ids)),
            short=int(np.any(certified & ~asked)),
            extra=certified.sum() - asked.sum(),
            prefix=prefix,
            round_max=max(a[0] for a in trace),
            filtered=max(a[1] for a in trace),
            sky=max(a[2] for a in trace),
            events=sum(a[3] for a in trace),
            micros=elapsed,
            wrong=0,
        )


def study(j, mode, which, cap):
    d = guided(j) if mode == "guide" else panel(j)
    lengths = np.array([len(p.split()) for p in full(j)["docs"]])
    cost = quantize(np.log(lengths))
    size = d["sizes"]
    low, high, truth, observed = conditional(d, which, cap)
    for i in range(len(truth)):
        cheap = np.argsort(-d["base"][i], kind="stable")
        priority = np.empty(len(cheap), int)
        priority[cheap] = np.arange(1, len(cheap) + 1)
        for k in (8, 32):
            for row in run_case(low[i], high[i], truth[i], cost, k, observed[i], size, priority):
                yield dict(mode=mode, book=j, row=i, cap=cap, k=k, **row)


def summarize(df, part):
    rows = []
    for (mode, k, grid), g in df.groupby(["mode", "k", "grid"]):
        med = g.quantile(0.5, numeric_only=True)
        a = g.groupby("book").mean(numeric_only=True).mean()
        entry = dict(
            mode=mode,
            k=k,
            grid=grid,
            n=len(g),
            books=g.book.nunique(),
            checks=g.checks.mean(),
            mean_book=a.checks,
            median=med.checks,
            p95=np.quantile(g.checks, 0.95),
            tokens=g.tokens.mean(),
            available=g.available.mean(),
            fraction=g.tokens.sum() / g.available.sum(),
            per_book=a.tokens,
            charged=g.tokens.sum(),
            prefix=g.prefix.mean(),
            fresh=g.checks.sum() - g.paid_guide.sum(),
            full=g.possible.sum(),
            rounds=g.rounds.mean(),
            max_rounds=g.rounds.max(),
            unique=g.unique.mean(),
            missed=g.missed.sum(),
            changed=g.changes.sum(),
            insufficient=g.short.sum(),
            extra=g.extra.mean(),
            ms=g.micros.mean() / 1.0e3,
            total_seconds=g.micros.sum() / 1.0e6,
            wrong=g.wrong.sum(),
        )
        for p in (8, 16, 32, 64, 96, 128, 256, 512):
            entry[f"fixed_{p}"] = (g.prefix <= p).mean()
        rows.append(entry)
    write(f"price_{part}", rows)
    df.groupby(["mode", "k", "grid", "book"]).mean(numeric_only=True).reset_index().to_csv(
        RESULTS / f"price_{part}_books.csv", index=False
    )


def run(part):
    records = []
    start = time.perf_counter()
    # Initialize the native extension before timing.
    winners([2, 1], [1, 1], 1)
    for mode, cfg in (("whole", BEST), ("guide", CHOICE)):
        setting = json.loads(cfg.read_text())
        learner = setting.get("learner", "full")
        cap = float(setting["preferred"].removeprefix("r"))
        for j in titles(part):
            records.extend(study(j, mode, learner, cap))
            print(part, mode, j, len(records), round(time.perf_counter() - start, 1), flush=True)
    df = pd.DataFrame(records)
    assert not df.wrong.sum()
    summarize(df, part)
    df.to_csv(RESULTS / f"price_{part}_requests.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)

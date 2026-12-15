"""Replay each scoring request with parallel batches. All decisions use only observed scores."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.price_path import quantize
from src.price_rounds import execute
from src.whole_rank import intercept

from .common import bootstrap, write
from .guide_language import CHOICE
from .guide_language import panel as guided
from .hop_data import titles
from .price_access import conditional
from .volume_data import full
from .whole_language import BEST, panel

LIMITS = (0, 5, 10, 25, 50, 100, 200)
ARMS = (
    ("none", 0),
    *[("refund", v) for v in LIMITS],
    ("once", 25),
    ("fixed", 16),
    ("fixed", 64),
    ("fixed", 256),
    ("geometric", 0),
    ("all", 0),
)


def trial(low, high, truth, cost, k, disclosed, size, forecast, seed):
    baseline = None
    for h in [0, *np.random.default_rng(seed).permutation(len(ARMS) - 1) + 1]:
        name, extra = ARMS[h]
        start = time.perf_counter_ns()
        out = execute(
            low, high, cost, k, disclosed, size, forecast, lambda idx: truth[idx], name, extra
        )
        elapsed = time.perf_counter_ns() - start
        charge = out.charge(size)
        if baseline is None:
            baseline = out
            minimum = charge
        assert np.array_equal(baseline.plan.ids, out.plan.ids)
        assert np.array_equal(baseline.plan.scores, out.plan.scores)
        assert out.paid[baseline.paid].all() and baseline.paid[out.necessary].all()
        limits = name in ("none", "once", "refund")
        if limits:
            assert charge * 100 <= minimum * (100 + extra)
        yield dict(
            policy=f"{name}_{extra}",
            reads=int(out.paid.sum()),
            tokens=charge,
            minimum=minimum,
            excess=charge - minimum,
            ratio=charge / minimum if minimum else (1 if charge == 0 else np.inf),
            batch=max(out.batches, default=0),
            rounds=len(out.batches),
            saved=len(baseline.batches) - len(out.batches),
            forced=int(size[out.necessary].sum()),
            micros=elapsed / 1e3,
            wrong=0,
            violation=int(limits and charge * 100 > minimum * (100 + extra)),
        )


def study(j, mode, cfg):
    which = cfg.get("learner", "full")
    cap = float(cfg["preferred"].removeprefix("r"))
    d = guided(j) if mode == "guide" else panel(j)
    cost = quantize(np.log([len(p.split()) for p in full(j)["docs"]]))
    low, high, truth, observed = conditional(d, which, cap)
    forecast = intercept(d["base"])
    for i in range(len(truth)):
        for k in (8, 32):
            for row in trial(
                low[i],
                high[i],
                truth[i],
                cost,
                k,
                observed[i],
                d["sizes"],
                forecast[i],
                41290 * j + i,
            ):
                yield dict(mode=mode, book=j, row=i, k=k, **row)


def summarize(df, part):
    small = []
    by = ["mode", "k", "policy"]
    for (mode, k, policy), d in df.groupby(by):
        _, lo, hi = bootstrap(d.saved.to_numpy(), d.book.to_numpy(), n=5000)
        small.append(
            dict(
                mode=mode,
                k=k,
                policy=policy,
                n=len(d),
                reads=d.reads.mean(),
                tokens=d.tokens.mean(),
                sum=d.tokens.sum(),
                minimum=d.minimum.sum(),
                ratio=d.tokens.sum() / d.minimum.sum(),
                worst=d.ratio.max(),
                rounds=d.rounds.mean(),
                median=d.rounds.median(),
                p95=np.quantile(d.rounds, 0.95),
                maximum=d.rounds.max(),
                batch=d.batch.max(),
                saved=d.saved.mean(),
                lo=lo,
                hi=hi,
                micros=d.micros.mean(),
                total_s=d.micros.sum() / 1e6,
                wrong=d.wrong.sum(),
                violations=d.violation.sum(),
            )
        )
    write(f"rounds_{part}", small)
    cols = by + ["book"]
    df.groupby(cols).mean(numeric_only=True).reset_index().to_csv(
        RESULTS / f"rounds_{part}_books.csv", index=False
    )


def run(part):
    records = []
    start = time.perf_counter()
    for mode, cfg in (("whole", BEST), ("guide", CHOICE)):
        setting = json.loads(cfg.read_text())
        for j in titles(part):
            records.extend(study(j, mode, setting))
            print(part, mode, j, len(records), round(time.perf_counter() - start, 1), flush=True)
    df = pd.DataFrame(records)
    ref = pd.read_csv(RESULTS / f"price_{part}_requests.csv")
    key = ["mode", "k", "book", "row"]
    oracle = ref.loc[ref.grid == 0].set_index(key)
    base = df.loc[df.policy == "none_0"].set_index(key).loc[oracle.index]
    assert np.array_equal(base.tokens, oracle.tokens)
    assert np.array_equal(base.rounds, oracle.rounds)
    summarize(df, part)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)

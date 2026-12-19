"""Does a single learned-utility field substitute for independent capped decisions?"""

import argparse
import time

import numpy as np

from src.data import RESULTS
from src.effort import allocate
from src.letter_levels import Layout
from src.level_batch import kernel as compiler
from src.runs import compile_runs, kernel

from .claim_eval import forecast
from .claim_fit import Batch
from .common import bootstrap, write
from .run_eval import read


def suite(name):
    t0 = time.perf_counter()
    p = Batch(name)
    words = p.data["meta"][:, 0].astype(int).clip(1)
    n = len(p.x)
    z, _, _, confidence, _ = forecast(p)
    t1 = time.perf_counter()
    kernel()
    compiler()
    t2 = time.perf_counter()
    lay = Layout.from_windows(p.x, z)
    t3 = time.perf_counter()
    log = [
        dict(stage="posterior_from_logits", mode="all", name="all", seconds=t1 - t0),
        dict(stage="layout", mode="all", name="all", seconds=t3 - t2),
    ]
    rows = []
    pairs = []
    outcomes = {}
    audit = []
    raw = {}
    rng = np.random.default_rng(187)

    def push(key, kind, arm, elapsed):
        log.append(dict(stage=key, mode=kind, name=arm, seconds=elapsed))

    def observe(method, mode, limit, ids, pred=None, upper=None, changes=None):
        k = method, mode, limit
        v = read(p, ids, words)
        outcomes[k] = v
        reward = np.nan if pred is None else float(np.mean(pred))
        high = np.nan if upper is None else float(np.mean(upper))
        if upper is not None and pred is not None:
            assert high + 1.0e-9 >= reward
        rows.append(
            dict(
                method=method,
                metric=mode,
                limit=limit,
                n=n,
                expected=reward,
                bound=high,
                difference=high - reward,
                folds=np.nan if changes is None else np.mean(changes),
                **{k: v0.mean() for k, v0 in v.items()},
                p95_sites=np.quantile(v["unique"], 0.95),
                p95_words=np.quantile(v["new_words"], 0.95),
            )
        )
        if limit in [33, 585] and method in [
            "exact",
            "path",
            "pooled",
            "restricted",
            "fraction",
            "member",
            "fraction_batch",
            "member_batch",
        ]:
            raw[f"{mode}_{method}"] = np.column_stack(
                [v[k] for k in ["union", "recall", "unique", "new_words", "runs", "empty"]]
            )
        print(
            name,
            method,
            mode,
            limit,
            round(v["union"].mean(), 4),
            round(v["unique"].mean(), 2),
            round(v["runs"].mean(), 2),
            round(reward, 6),
            round(high - reward, 6),
            flush=True,
        )

    for mode, cost, caps in [("sites", None, [20, 33, 40]), ("words", words, [364, 585, 695])]:
        stage = time.perf_counter()
        vals, work = lay.fit(cost)
        push("levels", mode, "path", time.perf_counter() - stage)
        stage = time.perf_counter()
        base, columns = lay.fit(cost, separate=False)
        push("levels", mode, "whole", time.perf_counter() - stage)
        diff = np.abs(base - vals)
        assert np.allclose(vals, base, rtol=1.0e-8, atol=1.0e-10)
        clients = rng.choice(n, size=min(n, 144), replace=False)
        witness = lay.verify(vals, cost, clients)
        assert witness[:, 1].max() < 1.0e-8
        audit.append(
            dict(
                mode=mode,
                n=n,
                sites=len(vals),
                values_per_question=len(vals) / n,
                bytes=vals.nbytes,
                contracted=work[:, 2].mean(),
                whole=columns[:, 2].mean(),
                max_depth=work[:, 1].max(),
                level_error=diff.max(),
                tested=len(witness),
                residual=witness[:, 1].max(),
                gap=witness[:, 2].max(),
                imbalance=np.abs(witness[:, 3]).max(),
            )
        )
        for arm in ["path", "fraction", "member"]:
            start = time.perf_counter()
            score = vals if arm == "path" else lay.marginal(cost, arm == "fraction")
            if arm != "path":
                push("scores", mode, arm, time.perf_counter() - start)
            for batch in [False, True]:
                tag = ("pooled" if arm == "path" else f"{arm}_batch") if batch else arm
                start = time.perf_counter()
                grid = (
                    lay.pooled(score, caps, cost, confidence)
                    if batch
                    else lay.single(score, caps, cost)
                )
                groups = [lay.matrix(m) for m, _ in grid]
                push("read", mode, tag, time.perf_counter() - start)
                last = np.zeros(len(vals), bool)
                for limit, (mask, high), ids in zip(caps, grid, groups, strict=True):
                    assert np.all(last <= mask)
                    last = mask
                    pred = bound = None
                    if arm == "path":
                        pred = lay.attained(mask) * confidence
                        bound = high / n if batch else high * confidence
                    observe(tag, mode, limit, ids, pred, bound, np.zeros(n))
        budgets = list(range(8, 49)) if mode == "sites" else caps
        start = time.perf_counter()
        ids, y, spent, _ = compile_runs(p.x, p.edges, z, budgets, cost)
        push("direct", mode, "exact", time.perf_counter() - start)
        assert np.all(spent <= np.array(budgets))
        prev = None
        for limit in caps:
            j = budgets.index(limit)
            actual = ids[:, j]
            paid = confidence * y[:, j]
            bound = next(
                r
                for r in rows
                if r["metric"] == mode and r["method"] == "path" and r["limit"] == limit
            )
            assert bound["bound"] + 1.0e-8 >= paid.mean() >= bound["expected"] - 1.0e-8
            removed = None
            if prev is not None:
                # Linear in the number of opened rows. Count previously visible sites absent now.
                before = prev + np.arange(n)[:, None] * int(p.edges[-1])
                after = actual + np.arange(n)[:, None] * int(p.edges[-1])
                removed = ((prev >= 0) & ~np.isin(before, after[actual >= 0], kind="sort")).sum(1)
            prev = actual
            observe("exact", mode, limit, actual, paid, None, removed)
            if mode == "sites":
                start = time.perf_counter()
                ids0, gap = allocate(y * confidence[:, None], int((limit - budgets[0]) * n))
                push("allocate", mode, f"restricted_{limit}", time.perf_counter() - start)
                optimum = confidence * y[p.i, ids0]
                observe(
                    "restricted", mode, limit, ids[p.i, ids0], optimum, optimum.mean() + gap / n
                )

    for (tag, mode, limit), v in outcomes.items():
        if tag not in ("path", "pooled"):
            continue
        for (ref, m, b), other in outcomes.items():
            if m != mode or b != limit or tag == ref:
                continue
            for metric in ("union", "recall", "unique", "new_words", "runs", "empty"):
                delta, lo, hi = bootstrap(v[metric] - other[metric], p.groups)
                pairs.append(
                    dict(
                        method=tag,
                        metric=mode,
                        limit=limit,
                        control=ref,
                        outcome=metric,
                        delta=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(f"levels_{name}", rows)
    write(f"levels_{name}_time", log)
    write(f"levels_{name}_audit", audit)
    write(f"levels_{name}_diff", pairs)
    np.savez_compressed(RESULTS / f"levels_{name}.npz", **raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=["cal", "trial", "hold"])
    for name in p.parse_args().names:
        suite(name)

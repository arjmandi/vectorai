"""Fresh real-model service for the calibrated two-screen policy and matched controls."""

import argparse
import time

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.ticket import screen

from .beam_live import Request, input_data, run_small
from .beam_policy import paired
from .common import write
from .guard_eval import settings
from .guard_live import Memo, addresses, handle, lexical, tokenizer
from .ticket_eval import BASIC, load

METHODS = (
    "beam2",
    "small_high",
    "both_strict",
    "gate_10",
    "gap_10",
    "gate_25",
    "gate_50",
    "gap_50",
    "gate_10_direct",
)


def serve(requests, method, nets, params, batch=12):
    from .pair_data import prep

    old, models, rules = params
    if method in BASIC:
        return handle(requests, method, nets, old, batch)
    beam, tok, small, prior = nets
    ledger = Memo(requests, tok, beam, batch)
    items = [x.lexical() for x in requests]
    # Two-document cases are already solved, so do not score them.
    plans = [
        prep(q, prior) if len(q["titles"]) > 2 else (np.array([0.0]), np.array([[0, 1]]))
        for q in items
    ]
    width = np.array([len(p) for p, _ in plans])
    pairs = [p for _, p in plans]
    rank = np.full((len(items), 4), -1.0e6)
    for i, (scores, _) in enumerate(plans):
        rank[i, : len(scores)] = scores

    def little(i, j):
        # Sparse subsets and arbitrary order are supported for later controls.
        subset = [None] * len(items)
        active = np.unique(i)
        col = np.zeros(len(i), int)
        for a in active:
            loc = np.flatnonzero(i == a)
            subset[a] = pairs[a][j[loc]]
            col[loc] = np.arange(len(loc))
        values = run_small(small, items, subset, active, ledger.used)
        return values[i, col]

    def big(i, j, d):
        rows = [(a, *pairs[a][b][:: 1 - 2 * u]) for a, b, u in zip(i, j, d, strict=True)]
        return ledger.run(rows, 2)

    r = screen(rank, width, little, big, models, old[-1], rules[method])
    ask = np.flatnonzero(r.chosen == 4)
    additional = ledger.search(ask, int(r.base[-1]))
    ledger.used[ask, 4] = 1
    result = []
    for i, (q, k) in enumerate(zip(requests, r.chosen, strict=True)):
        a, b = pairs[i][k] if k < 4 else additional[i]
        result.append((q.titles[a], q.titles[b]))
    return result, ledger.used, ledger.elapsed, ledger.rounds


def check(n, methods):
    from .beam_live_check import Lookup
    from .duet_scores import Panel

    d = Panel("tune")
    use, qs = input_data("tune", n)
    tok = tokenizer()
    lookup = Lookup()
    with np.load(CACHE / "joint-pair-tune.npz") as f:
        ptr, raw = f["offsets"], f["ids"]
    for a in use:
        for j in np.flatnonzero(np.isfinite(d.one[a])):
            lookup.by_id[1, tuple(d.pool.sequence(a, j))] = d.one[a, j]
        for j, k in zip(*np.where(np.isfinite(d.two[a])), strict=True):
            lookup.by_id[2, tuple(d.pool.sequence(a, j, k))] = d.two[a, j, k]
        for j in range(d.width[a]):
            p = 4 * a + j
            lookup.by_id[0, tuple(raw[ptr[p] : ptr[p + 1]])] = d.small[a, j]
            for t in (0, 1):
                pair = d.ids[a, j][:: 1 - 2 * t]
                lookup.by_id[2, tuple(d.pool.sequence(a, *pair))] = d.obs[a, j, t]
    lex = lexical()
    params = (settings(), *load())
    with np.load(RESULTS / "ticket_tune.npz") as f:
        for k in methods:
            j = list(f["method"]).index(k)
            out, c, _, _ = serve(qs, k, (lookup, tok, lookup, lex), params)
            assert np.array_equal(addresses(qs, out), f["ids"][j, use]), k
            assert np.array_equal(c, f["costs"][j, use]), k
            print(k, n, "verified", flush=True)


def bench(start, n, block, batch, root, methods):
    import mlx.core as mx

    from src.beam import Beam

    from .pair_net import model

    order, qs = input_data("test", start + n)
    order, qs = order[start:], qs[start:]
    readings = []
    t = time.perf_counter()
    beam = Beam()
    tok = tokenizer()
    mx.synchronize()
    readings.append(
        dict(
            part="beam",
            seconds=time.perf_counter() - t,
            weight_bytes=sum(x.nbytes for x in beam.w.values()),
        )
    )
    t = time.perf_counter()
    small = model("fit")
    mx.synchronize()
    readings.append(
        dict(
            part="small",
            seconds=time.perf_counter() - t,
            weight_bytes=sum(x.nbytes for x in small.w.values()),
        )
    )
    t = time.perf_counter()
    lex = lexical()
    old = settings()
    readings.append(
        dict(
            part="lex",
            seconds=time.perf_counter() - t,
            weight_bytes=(OUT / "hot-links.cbm").stat().st_size,
        )
    )
    t = time.perf_counter()
    params = (old, *load())
    readings.append(
        dict(
            part="ticket",
            seconds=time.perf_counter() - t,
            weight_bytes=sum((OUT / f"ticket_{i}.cbm").stat().st_size for i in [0, 1]),
        )
    )
    nets = (beam, tok, small, lex)
    sample = Request(
        "Which two names refer to the same river?",
        ["North", "South", "East", "West"],
        [[v + " is a river."] for v in "ABCD"],
    )
    t = time.perf_counter()
    for k in ("beam2", "small_high", "both_strict", "gate_10"):
        serve([sample], k, nets, params, batch)
    mx.synchronize()
    readings.append(dict(part="disjoint_warmup", seconds=time.perf_counter() - t, weight_bytes=0))
    write(root + "_setup", readings)
    rng = np.random.default_rng(34917)
    traces = []
    ids = {k: [] for k in methods}
    costs = {k: [] for k in methods}
    begin = time.perf_counter()
    for left in range(0, n, block):
        part = qs[left : left + block]
        for slot, k in enumerate(rng.permutation(methods)):
            mx.synchronize()
            t = time.perf_counter()
            out, paid, backend, rounds = serve(part, k, nets, params, batch)
            mx.synchronize()
            secs = time.perf_counter() - t
            ids[k].extend(addresses(part, out))
            costs[k].extend(paid)
            traces.append(
                dict(
                    block=left,
                    slot=slot,
                    method=k,
                    n=len(part),
                    seconds=secs,
                    beam_s=backend,
                    rounds=rounds,
                    calls=paid[:, 0].sum(),
                    tokens=paid[:, 1].sum(),
                    tiny=paid[:, 2].sum(),
                    tiny_tokens=paid[:, 3].sum(),
                    delegate=paid[:, 4].sum(),
                )
            )
            print(left, k, round(secs, 2), round(time.perf_counter() - begin, 1), flush=True)
        write(root + "_blocks", traces)
        np.savez_compressed(
            RESULTS / (root + ".npz"),
            method=methods,
            rows=order[: left + len(part)],
            ids=list(ids.values()),
            costs=list(costs.values()),
        )
    report(root)


def report(root):
    import pandas as pd

    with np.load(RESULTS / (root + ".npz")) as f:
        methods = list(f["method"])
        ix = f["rows"]
        ids = f["ids"]
        paid = f["costs"]
    with np.load(RESULTS / "ticket_test.npz") as f:
        group = list(f["method"])
        saved = f["ids"][:, ix]
        budget = f["costs"][:, ix]
    with np.load(RESULTS / "hot_test_predictions.npz") as f:
        y = f["y"][ix]
    t = pd.read_csv(RESULTS / (root + "_blocks.csv")).pivot(
        index="block", columns="method", values="seconds"
    )
    s = pd.read_csv(RESULTS / (root + "_setup.csv")).set_index("part").seconds
    draw = np.random.default_rng(11289).integers(len(t), size=(5000, len(t)))
    logs = []
    fees = {}
    good = {}
    for i, k in enumerate(methods):
        extra = s.lex + s.small if not k.startswith("beam") else 0
        if k not in BASIC and not k.startswith("gap"):
            extra += s.ticket
        fees[k] = s.beam + extra
        good[k] = (np.take_along_axis(y, ids[i], axis=1).sum(1) == 2).astype(int)
        j = group.index(k)
        wrong = (np.sort(ids[i], axis=1) != np.sort(saved[j], axis=1)).any(1)
        logs.append(
            dict(
                method=k,
                n=len(ix),
                correct=good[k].sum(),
                em=good[k].mean(),
                service=t[k].sum(),
                load=fees[k],
                total=t[k].sum() + fees[k],
                calls=paid[i, :, 0].mean(),
                tokens=paid[i, :, 1].mean(),
                small=paid[i, :, 2].mean(),
                tiny=paid[i, :, 3].mean(),
                search=paid[i, :, 4].mean(),
                changes=wrong.sum(),
                cost_changes=(paid[i] != budget[j]).any(1).sum(),
            )
        )
    write(root, logs)
    comp = []
    for k in methods:
        v = t[k].to_numpy()
        for other in methods:
            if k == other:
                continue
            u = t[other].to_numpy()
            for phase in ("service", "with_load"):
                a, b = (fees[other], fees[k]) if phase == "with_load" else (0, 0)
                lo, hi = np.quantile((u[draw].sum(1) + a) / (v[draw].sum(1) + b), [0.025, 0.975])
                comp.append(
                    dict(
                        method=k,
                        baseline=other,
                        phase=phase,
                        ratio=(u.sum() + a) / (v.sum() + b),
                        time_lo=lo,
                        time_hi=hi,
                        **paired(good[k] - good[other]),
                    )
                )
    write(root + "_diff", comp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--start", type=int, default=768)
    p.add_argument("--n", type=int, default=768)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--name", default="ticket_live")
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    a = p.parse_args()
    if a.check:
        check(a.n, a.methods)
    elif a.report:
        report(a.name)
    else:
        bench(a.start, a.n, a.block, a.batch, a.name, a.methods)

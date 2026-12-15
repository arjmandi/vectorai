"""Fresh, per-request scoring with reuse, separate wall time and fixed-score replay."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier
from sentencepiece import SentencePieceProcessor

from src.data import CACHE, OUT, RESULTS

from .beam_live import Encoded, Request, input_data
from .beam_policy import paired
from .common import write
from .guard_eval import METHODS, route, settings


class Memo(Encoded):
    def __init__(self, *args):
        super().__init__(*args)
        self.scores = {}

    def run(self, groups, stage):
        if stage == 1:
            return super().run(groups, stage)
        new = [g for g in groups if g not in self.scores]
        if len(set(new)) != len(new):
            raise ArithmeticError("Repeated probe inside batch")
        vals = super().run(new, stage)
        self.scores.update(zip(new, vals, strict=True))
        return np.array([self.scores[g] for g in groups])


def handle(requests, method, models, params, batch=12):
    from .pair_data import enc, prep

    beam, tok, small, prior = models
    net = Memo(requests, tok, beam, batch)
    row = np.flatnonzero([len(q.titles) > 2 for q in requests])
    n = len(row)
    result = np.tile([0, 1], (len(requests), 1))
    if n and method.startswith("beam"):
        ask = row
        fallback = method
    elif n:
        items = [requests[i].lexical() for i in row]
        plans = [prep(q, prior) for q in items]
        width = np.asarray([len(x) for x, _ in plans])
        ranks = np.full((n, 4), -1.0e6)
        for t, (x, _) in enumerate(plans):
            ranks[t, : len(x)] = x

        def little(i, j):
            # For a given row tokenize the question and relevant titles once per wave.
            seq = [None] * len(i)
            for a in np.unique(i):
                slots = np.flatnonzero(i == a)
                x = items[a]
                ids = enc(x["q"], x["titles"], x["docs"], plans[a][1][j[slots]], small.t)
                for pos, arr in zip(slots, ids, strict=True):
                    seq[pos] = arr
            lens = np.asarray(list(map(len, seq)), int)
            np.add.at(net.used[:, 2], row[i], 1)
            np.add.at(net.used[:, 3], row[i], lens)
            perm = np.argsort(lens, kind="stable")
            vals = np.empty(len(i), float)
            for start in range(0, len(i), 32):
                take = perm[start : start + 32]
                m = ((lens[take[-1]] + 7) // 8) * 8
                z = np.full((len(take), m), small.pad, np.int32)
                for u, v in enumerate(take):
                    z[u, : lens[v]] = seq[v]
                vals[take] = small.predict(z).reshape(-1)
            return vals

        def big(i, j, d):
            order = []
            for a, b, v in zip(i, j, d, strict=True):
                x, y = plans[a][1][b]
                order.append((row[a], y, x) if v else (row[a], x, y))
            return net.run(order, 2)

        sel, fallback = route(method, ranks, width, little, big, params)
        ask = row[sel == 4]
        for a, b in enumerate(sel):
            if b < 4:
                result[row[a]] = plans[a][1][b]
    else:
        ask = row
        fallback = "beam2"
    for i, answer in net.search(ask, int(fallback[-1])).items():
        result[i] = answer
    net.used[ask, 4] = 1
    output = [(q.titles[a], q.titles[b]) for q, (a, b) in zip(requests, result, strict=True)]
    return output, net.used, net.elapsed, net.rounds


def lexical():
    return CatBoostClassifier().load_model(str(OUT / "hot-links.cbm"))


def tokenizer():
    return SentencePieceProcessor(model_file=str(CACHE / "beam/spm.model"))


def addresses(part, out):
    return np.array(
        [(q.titles.index(a), q.titles.index(b)) for q, (a, b) in zip(part, out, strict=True)]
    )


def check(n=96):
    from .beam_live_check import Lookup
    from .duet_scores import Panel

    split = "tune"
    d = Panel(split)
    ix, qs = input_data(split, n)
    tok = tokenizer()
    lookup = Lookup()
    lex = lexical()
    with np.load(CACHE / f"joint-pair-{split}.npz") as f:
        ptr, raw = f["offsets"], f["ids"]
    for a in ix:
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
    with np.load(RESULTS / f"guard_{split}.npz") as f:
        for i, k in enumerate(f["method"]):
            out, paid, _, _ = handle(qs, k, (lookup, tok, lookup, lex), settings())
            assert np.array_equal(addresses(qs, out), f["ids"][i, ix]), k
            assert np.array_equal(paid, f["costs"][i, ix]), k
            print("verified", k, len(ix), flush=True)


def bench(start, n, block, batch, root, methods):
    import mlx.core as mx

    from src.beam import Beam

    from .pair_net import model

    order, qs = input_data("test", start + n)
    order = order[start:]
    qs = qs[start:]
    params = settings()
    setup = []
    now = time.perf_counter()
    beam = Beam()
    tok = tokenizer()
    mx.synchronize()
    setup.append(
        dict(
            part="beam",
            seconds=time.perf_counter() - now,
            weight_bytes=sum(x.nbytes for x in beam.w.values()),
        )
    )
    now = time.perf_counter()
    small = model("fit")
    mx.synchronize()
    setup.append(
        dict(
            part="small",
            seconds=time.perf_counter() - now,
            weight_bytes=sum(x.nbytes for x in small.w.values()),
        )
    )
    now = time.perf_counter()
    lex = lexical()
    setup.append(
        dict(
            part="prior",
            seconds=time.perf_counter() - now,
            weight_bytes=(OUT / "hot-links.cbm").stat().st_size,
        )
    )
    nets = (beam, tok, small, lex)
    warm = Request(
        "Which two names refer to the same river?",
        ["North", "South", "East", "West"],
        [[v + " is a river."] for v in "ABCD"],
    )
    now = time.perf_counter()
    for opts in ["beam2", "small_high", "both_strict"]:
        handle([warm], opts, nets, params, batch)
    mx.synchronize()
    setup.append(dict(part="disjoint_warmup", seconds=time.perf_counter() - now, weight_bytes=0))
    write(root + "_setup", setup)
    rng = np.random.default_rng(34916)
    records = []
    ids = {k: [] for k in methods}
    counts = {k: [] for k in methods}
    begin = time.perf_counter()
    for offset in range(0, n, block):
        part = qs[offset : offset + block]
        for rank, op in enumerate(rng.permutation(methods)):
            mx.synchronize()
            now = time.perf_counter()
            out, paid, elapsed, rounds = handle(part, op, nets, params, batch)
            mx.synchronize()
            secs = time.perf_counter() - now
            ids[op].extend(addresses(part, out))
            counts[op].extend(paid)
            records.append(
                dict(
                    block=offset,
                    n=len(part),
                    slot=rank,
                    method=op,
                    seconds=secs,
                    beam_s=elapsed,
                    inputs=paid[:, 0].sum(),
                    tokens=paid[:, 1].sum(),
                    small=paid[:, 2].sum(),
                    small_tokens=paid[:, 3].sum(),
                    delegated=paid[:, 4].sum(),
                    rounds=rounds,
                )
            )
            print(
                offset,
                op,
                round(secs, 2),
                int(paid[:, 0].sum()),
                round(time.perf_counter() - begin, 1),
                flush=True,
            )
        write(root + "_blocks", records)
        np.savez_compressed(
            RESULTS / (root + ".npz"),
            method=methods,
            rows=order[: offset + len(part)],
            ids=np.array(list(ids.values())),
            costs=np.array(list(counts.values())),
        )
    report(root)


def report(root):
    import pandas as pd

    with np.load(RESULTS / (root + ".npz")) as f:
        order = f["rows"]
        ids = f["ids"]
        methods = list(f["method"])
        paid = f["costs"]
    with np.load(RESULTS / "guard_test.npz") as f:
        group = list(f["method"])
        old = f["ids"][:, order]
        expect = f["costs"][:, order]
    with np.load(RESULTS / "hot_test_predictions.npz") as f:
        truth = f["y"][order].astype(int)
    timings = pd.read_csv(RESULTS / (root + "_blocks.csv")).pivot(
        index="block", columns="method", values="seconds"
    )
    setup = pd.read_csv(RESULTS / (root + "_setup.csv")).set_index("part").seconds
    draw = np.random.default_rng(851).integers(len(timings), size=(4000, len(timings)))
    output = []
    fixed = {}
    score = {}
    for i, k in enumerate(methods):
        fixed[k] = setup.beam + (0 if k.startswith("beam") else setup.prior)
        if k.startswith(("small", "both")) or k in ("protected", "earlier"):
            fixed[k] += setup.small
        hit = np.take_along_axis(truth, ids[i], axis=1).sum(1)
        score[k] = (hit == 2).astype(int)
        j = group.index(k)
        wrong = (np.sort(ids[i], axis=1) != np.sort(old[j], axis=1)).any(1)
        out = dict(
            method=k,
            n=len(order),
            em=score[k].mean(),
            pair_f1=hit.mean() / 2,
            seconds=timings[k].sum(),
            setup=fixed[k],
            total_s=fixed[k] + timings[k].sum(),
            qps=len(order) / timings[k].sum(),
            inputs=paid[i, :, 0].mean(),
            tokens=paid[i, :, 1].mean(),
            small=paid[i, :, 2].mean(),
            tiny=paid[i, :, 3].mean(),
            delegated=paid[i, :, 4].mean(),
            changes=wrong.sum(),
            cost_changes=(paid[i] != expect[j]).any(1).sum(),
        )
        output.append(out)
    write(root, output)
    compare = []
    for k in methods:
        v = timings[k].to_numpy()
        for other in methods:
            if k == other:
                continue
            a = timings[other].to_numpy()
            delta = paired(score[k] - score[other])
            for phase in ["service", "with_load"]:
                x, y = (0, 0) if phase == "service" else (fixed[other], fixed[k])
                lo, hi = np.quantile((a[draw].sum(1) + x) / (v[draw].sum(1) + y), [0.025, 0.975])
                compare.append(
                    dict(
                        method=k,
                        baseline=other,
                        phase=phase,
                        ratio=(a.sum() + x) / (v.sum() + y),
                        time_lo=lo,
                        time_hi=hi,
                        **delta,
                    )
                )
    write(root + "_diff", compare)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--start", type=int, default=384)
    p.add_argument("--n", type=int, default=384)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--name", default="guard_live")
    p.add_argument("--methods", nargs="*", default=list(METHODS))
    opt = p.parse_args()
    if opt.check:
        check(opt.n)
    elif opt.report:
        report(opt.name)
    else:
        bench(opt.start, opt.n, opt.block, opt.batch, opt.name, opt.methods)

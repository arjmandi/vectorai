"""Time the whole reader, including passage preparation and the direct pretokenized controls."""

import argparse
import csv
import json
import resource
import time

import mlx.core as mx
import numpy as np
import pandas as pd

from src.aperture import Head
from src.data import CACHE, OUT, RESULTS, squad
from src.lens import Reader
from src.lens import write as encode
from src.net import Net

from .common import bootstrap, score, write
from .live import population

STAGES = ["retrieve", "pointer", "packing", "probe", "reader", "format"]


def sync():
    mx.synchronize()
    return time.perf_counter()


def point(cfg):
    return (
        cfg.get("gain", 0.0) != 0.0
        or cfg.get("exit_at", 0.0) < 0
        or cfg.get("only")
        or "probe" in cfg
        or "crop" in cfg
        or "competition" in cfg
    )


def controls():
    return {
        k: dict(defer=k)
        for k in [
            "fixed1",
            "fixed2",
            "fixed4",
            "fixed8",
            "two-1.5",
            "two-1.7",
            "dual-1.5",
            "dual-1.7",
        ]
    }


def run(name, split, tag, n, block, batch, bits, policy, profile):
    data = squad(split)
    rows = population(data)
    if n + 16 > len(rows):
        raise ValueError("Insufficient independent warmup questions")
    warm = rows[-16:]
    rows = rows[:n]
    opening = sync()
    encoder = Net("bge")
    network = Net("reader")
    head = Head(tag)
    init = sync() - opening
    cfg = json.loads((OUT / f"pointer_{tag}.json").read_text())
    encoder.embed(["warm encoder"])
    network.batch([("Which word?", "Just one word.")])
    setup = []
    readers = {}
    for use in [False, True]:
        kind = "pointer" if use else "direct"
        path = CACHE / f"{name}_index_{kind}"
        shared = sum((CACHE / x / "model.safetensors").stat().st_size for x in ["bge", "reader"])
        shared += (OUT / "prior.cbm").stat().st_size
        layer = head if use else None
        if use:
            shared += (OUT / f"aperture-{tag}.safetensors").stat().st_size
        tick = sync()
        size = encode(path, encoder, layer, data.docs, bits)
        encoded = sync()
        readers[use] = Reader(path, encoder, network, layer, cfg)
        ready = sync()
        entry = dict(
            kind=kind,
            docs=len(data.docs),
            tokens=len(readers[use].docs.token),
            bytes=size,
            shared=shared,
            write=encoded - tick,
            reload=ready - encoded,
            load_models=init,
            bits=bits if use else 0,
        )
        setup.append(entry)
        print(entry, flush=True)
    write(name + "_setup", setup)
    raw = []
    logs = []
    answers = {k: [] for k in policy}
    saved = []
    for name0, c in policy.items():
        result = readers[bool(point(c))].read([data.queries[j] for j in warm], c, batch)
        assert len(result) == len(warm)
        saved.append(
            dict(method=name0, kind="pointer" if point(c) else "direct", settings=json.dumps(c))
        )
    write(name + "_plan", saved)
    rng = np.random.default_rng(9987)
    t0 = sync()
    with (CACHE / f"{name}-events.csv").open("w") as f:
        writer = None
        for start in range(0, n, block):
            use = rows[start : start + block]
            q = [data.queries[i] for i in use]
            for loc, k in enumerate(rng.permutation(list(policy)).tolist()):
                c = policy[k]
                reader = readers[bool(point(c))]
                start_s = sync()
                times = [start_s]
                stage = {v: 0.0 for v in STAGES}

                def tick(label, times=times, stage=stage):
                    times.append(sync())
                    stage[label] += times[-1] - times[-2]

                result = reader.read(q, c, batch, tick if profile else None)
                elapsed = sync() - start_s
                record = dict(
                    method=k,
                    block=start // block,
                    order=loc,
                    n=len(q),
                    seconds=elapsed,
                    reads=sum(r.visits for r in result),
                    tokens=sum(r.tokens for r in result),
                    **stage,
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
                logs.append(record)
                for i, r in zip(use, result, strict=True):
                    assert 0 <= r.left < r.right <= len(data.docs[r.passage])
                    assert r.answer == data.docs[r.passage][r.left : r.right]
                    em, f1 = score(r.answer, data.refs[i])
                    hit = float(data.labels[i] == r.passage)
                    answers[k].append(
                        [
                            int(i),
                            int(r.passage),
                            r.left,
                            r.right,
                            em,
                            f1,
                            hit,
                            hit * f1,
                            r.visits,
                            r.tokens,
                            r.rank,
                            int(r.level == "pointer" and r.visits == 0),
                            int(r.level == "probe"),
                        ]
                    )
            f.flush()
            if start % (4 * block) == 0 or start + block >= n:
                print(
                    "live",
                    name,
                    start + len(q),
                    n,
                    round(sync() - t0, 2),
                    "peak",
                    round(mx.get_peak_memory() / 1e6),
                    flush=True,
                )
    write(name + "_events", logs)
    raw.append(
        dict(
            split=split,
            requests=n,
            warmup=len(warm),
            block=block,
            batch=batch,
            bits=bits,
            profile=profile,
            host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=mx.get_peak_memory(),
            elapsed=sync() - t0,
        )
    )
    write(name + "_runtime", raw)
    np.savez_compressed(
        RESULTS / (name + ".npz"), **{k: np.asarray(v, "d") for k, v in answers.items()}
    )
    summarize(name, split)


def summarize(name, split):
    data = squad(split)
    launch = pd.read_csv(RESULTS / f"{name}_setup.csv").set_index("kind")
    plan = pd.read_csv(RESULTS / f"{name}_plan.csv").set_index("method")
    e = pd.read_csv(RESULTS / f"{name}_events.csv")
    events = {}
    overhead = {}
    accuracy = {}
    totals = []
    with np.load(RESULTS / f"{name}.npz") as f:
        first = None
        for k in f:
            a = f[k]
            if first is None:
                rows = a[:, 0].astype(int)
                assert len({data.queries[i] for i in rows}) == len(rows)
                first = rows
            assert np.array_equal(a[:, 0], first)
            kind = plan.loc[k, "kind"]
            setup = launch.loc[kind]
            logs = e[e.method == k]
            assert logs.n.sum() == len(a)
            price = setup["write"] + setup["reload"]
            elapsed = logs.seconds.sum()
            events[k] = logs.seconds.values
            overhead[k] = price
            accuracy[k] = a
            z = dict(
                method=k,
                kind=kind,
                n=len(a),
                seconds=price + elapsed,
                write_load=price,
                service=elapsed,
                ms=1000 * elapsed / len(a),
                reads=a[:, 8].mean(),
                tokens=a[:, 9].mean(),
                em=a[:, 4].mean(),
                f1=a[:, 5].mean(),
                hit=a[:, 6].mean(),
                grounded=a[:, 7].mean(),
                early=a[:, 11].mean(),
                probe=a[:, 12].mean(),
                bytes=setup["bytes"],
                p95_batch_s=logs.seconds.quantile(0.95),
            )
            print(
                name,
                k,
                *[round(z[j], 5) for j in ["seconds", "reads", "tokens", "f1", "hit", "early"]],
                flush=True,
            )
            totals.append(z)
    write(name, totals)
    curve = []
    ci = []
    rng = np.random.default_rng(331)
    blocks = len(events[next(iter(events))])
    sample = rng.integers(blocks, size=(4000, blocks))
    for k, v in accuracy.items():
        for q in (1, 100, 1000, 10000, 100000):
            curve.append(
                dict(
                    method=k,
                    n=q,
                    total_s=overhead[k] + q / len(v) * sum(events[k]),
                    measured=int(q == len(v)),
                )
            )
        for b, w in accuracy.items():
            if k == b:
                continue
            ratio = (events[b][sample].sum(1) + overhead[b]) / (
                events[k][sample].sum(1) + overhead[k]
            )
            tlo, thi = np.quantile(ratio, [0.025, 0.975])
            z = dict(
                method=k,
                baseline=b,
                ratio=(events[b].sum() + overhead[b]) / (events[k].sum() + overhead[k]),
                lo=tlo,
                hi=thi,
            )
            for tag, index in [("f1", 5), ("hit", 6), ("grounded", 7)]:
                d, a, u = bootstrap(v[:, index] - w[:, index], data.cluster[first])
                z.update({tag: d, tag + "_lo": a, tag + "_hi": u})
            ci.append(z)
    write(name + "_curve", curve)
    if ci:
        write(name + "_diff", ci)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="tune", choices=["tune", "check", "test"])
    p.add_argument("--name", default="lens_pilot")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--tag", default="main")
    p.add_argument("--settings")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(a.name, a.split)
    else:
        methods = (
            json.loads(open(a.settings).read())
            if a.settings
            else dict(controls(), pointer=dict(only=True))
        )
        run(a.name, a.split, a.tag, a.n, a.block, a.batch, a.bits, methods, a.profile)

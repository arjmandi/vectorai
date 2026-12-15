"""Write once and serve distinct questions, synchronously, with no passage-logit replay."""

import argparse
import csv
import json
import platform
import resource
import subprocess
import time

import mlx.core as mx
import numpy as np

from src.data import CACHE, OUT, RESULTS, key, squad
from src.library import Reader, serialize
from src.net import Net
from src.read import SpanReader

from .common import score, write


def population(d):
    # First occurrence in hash order. A workload never repeats a question string.
    order = sorted(range(len(d.ids)), key=lambda i: key("live:" + d.ids[i]))
    seen = set()
    ids = []
    for i in order:
        if d.queries[i] not in seen:
            seen.add(d.queries[i])
            ids.append(i)
    return np.array(ids)


def sync():
    mx.synchronize()
    return time.perf_counter()


def index_name(method):
    if method.startswith("lex"):
        return "bm"
    if method.startswith("split-"):
        return "split"
    return "hybrid"


def run(n, block, methods, name, batch=32, extension=None):
    d = squad("test")
    order = population(d)
    if n + 16 > len(order):
        raise ValueError("Not enough distinct queries and warmups")
    warm = order[-16:]
    order = order[:n]
    start = sync()
    enc = Net("bge")
    span = SpanReader()
    loaded = sync() - start
    # Common model initialization, separate indexes and reader construction.
    enc.embed(["warm model"], query=True)
    span([("Which word?", "Here is one word.")])
    count = len(d.docs)
    instances = {}
    setup = []
    for kind in ["hybrid", "bm"]:
        if kind == "bm" and not any(x.startswith("lex") for x in methods):
            continue
        output = CACHE / f"{name}-{kind}.vzm"
        t0 = sync()
        serialize(d.docs, enc, output, kind)
        t1 = sync()
        instances[kind] = Reader(output, enc, span)
        t2 = sync()
        setup.append(
            dict(
                index=kind,
                docs=count,
                raw_bytes=sum(len(t.encode()) for t in d.docs),
                archive_bytes=output.stat().st_size,
                source_zstd=sum(map(len, instances[kind].pages.pages)),
                write_s=t1 - t0,
                load_s=t2 - t1,
                shared_load_s=loaded,
                shared_weights=sum(
                    (CACHE / x / "model.safetensors").stat().st_size
                    for x in (["bge", "reader"] if kind == "hybrid" else ["reader"])
                ),
                ranker=(OUT / "prior.cbm").stat().st_size if kind == "hybrid" else 0,
            )
        )
        print(setup[-1], flush=True)
    if extension:
        instances["split"], extra = extension(name, d.docs, setup[0], enc)
        setup.append(extra)
        print(extra, flush=True)
    write(name + "_setup", setup)

    def ask(tag, bundle):
        rt = instances[index_name(tag)]
        code = tag.removeprefix("lex").removeprefix("split-")
        if tag.startswith("split-"):
            rt.span.begin(bundle)
        if code.startswith("wide-"):
            return rt.read(bundle, code.removeprefix("wide-"), (1, 2, 4, 8), batch=batch)
        return rt.read(bundle, code, batch=batch)

    for tag in methods:
        v = ask(tag, [d.queries[i] for i in warm])
        assert len(v) == len(warm)
    rng = np.random.default_rng(9987)
    trials = []
    scores = {k: [] for k in methods}
    t0 = sync()
    rawfile = CACHE / (name + "-events.csv")
    with rawfile.open("w") as f:
        writer = None
        for start in range(0, n, block):
            ids = order[start : start + block]
            q = [d.queries[i] for i in ids]
            for loc, tag in enumerate(rng.permutation(methods).tolist()):
                tick = sync()
                out = ask(tag, q)
                elapsed = sync() - tick
                rec = dict(
                    method=tag,
                    block=start // block,
                    order=loc,
                    n=len(ids),
                    seconds=elapsed,
                    reads=sum(x.reads for x in out),
                    tokens=sum(x.tokens for x in out),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=rec.keys())
                    writer.writeheader()
                writer.writerow(rec)
                trials.append(rec)
                for j, a in zip(ids, out, strict=True):
                    assert (
                        a.evidence == d.docs[a.passage]
                        and d.docs[a.passage][a.start : a.end] == a.answer
                    )
                    em, f1 = score(a.answer, d.refs[j])
                    hit = int(a.passage == d.labels[j])
                    scores[tag].append(
                        [
                            int(j),
                            em,
                            f1,
                            hit,
                            f1 * hit,
                            a.reads,
                            a.chosen_rank,
                            a.passage,
                            a.start,
                            a.end,
                            a.tokens,
                        ]
                    )
            f.flush()
            if start % (max(1, 512 // block) * block) == 0:
                print(name, start, "elapsed", round(sync() - t0, 2), flush=True)
    write(name + "_blocks", trials)
    matrix = {k: np.asarray(v) for k, v in scores.items()}
    summarize(name, setup, trials, matrix)
    np.savez_compressed(
        RESULTS / (name + "_decisions.npz"),
        columns=[
            "row",
            "em",
            "f1",
            "hit",
            "grounded",
            "reads",
            "rank",
            "pid",
            "start",
            "end",
            "tokens",
        ],
        **matrix,
    )
    machine = dict(
        system=platform.platform(),
        chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip(),
        memory=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        python=platform.python_version(),
        batch=batch,
        requests_per_block=block,
        distinct=n,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_mlx=mx.get_peak_memory(),
    )
    (RESULTS / (name + "_host.json")).write_text(json.dumps(machine, indent=2) + "\n")


def summarize(name, setup, trials, matrix):
    rows = []
    cost = []
    for k, x in matrix.items():
        subset = [v for v in trials if v["method"] == k]
        info = next(v for v in setup if v["index"] == index_name(k))
        build = info["write_s"] + info["load_s"]
        elapsed = sum(v["seconds"] for v in subset)
        n = len(x)
        row = dict(
            policy=k,
            n=n,
            mean_reads=x[:, 5].mean(),
            p95_reads=np.quantile(x[:, 5], 0.95),
            mean_tokens=x[:, 10].mean(),
            em=x[:, 1].mean(),
            f1=x[:, 2].mean(),
            hit=x[:, 3].mean(),
            grounded=x[:, 4].mean(),
            build_s=build,
            service_s=elapsed,
            total_s=elapsed + build,
            mean_ms=1000 * elapsed / n,
            p50_block_ms=1000 * np.median([s["seconds"] for s in subset]),
            p95_block_ms=1000 * np.quantile([s["seconds"] for s in subset], 0.95),
        )
        rows.append(row)
        print(
            k,
            *[round(row[t], 5) for t in ["mean_reads", "f1", "hit", "mean_ms", "total_s"]],
            flush=True,
        )
        for size in [1, 100, 1000, 10000, 100000]:
            cost.append(
                dict(
                    policy=k,
                    questions=size,
                    measured=(size == n),
                    total_s=build + size * elapsed / n,
                    amortized_ms=1000 * (build / size + elapsed / n),
                )
            )
    write(name, rows)
    write(name + "_curve", cost)
    diffs = []
    for target in ["two-1.7", "balanced", "protect", "fast"]:
        if target not in matrix:
            continue
        x = np.array([v["seconds"] for v in trials if v["method"] == target])
        rng = np.random.default_rng(559)
        ids = rng.integers(len(x), size=(4000, len(x)))
        for k in matrix:
            y = np.array([v["seconds"] for v in trials if v["method"] == k])
            ratio = y[ids].sum(1) / x[ids].sum(1)
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            diffs.append(
                dict(policy=target, control=k, service_ratio=y.sum() / x.sum(), lo=lo, hi=hi)
            )
    if diffs:
        write(name + "_paired", diffs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--methods",
        nargs="+",
        default=[
            "fixed1",
            "fixed2",
            "fixed4",
            "fixed8",
            "balanced",
            "fast",
            "two-1.7",
            "dual-1.5",
            "dual-1.7",
            "gap-2.5",
            "protect",
            "calibrated",
            "lexfixed4",
        ],
    )
    p.add_argument("--name", default="live")
    run(**vars(p.parse_args()))

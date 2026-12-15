"""Fully execute the frozen published interfaces, charging every call and serialization."""

import gc
import hashlib
import random
import sys
import zlib
from itertools import batched
from time import perf_counter

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS
from src.two_edges import bio
from src.two_sentences import local
from src.two_titles import article, title
from src.twowiki import HOME, content_id, rows, separated

from .common import write
from .two_config import TIMED, arms
from .two_load import load
from .two_titles import december, tasks

SIZE = 10000
BLOCK = 512
BATCH = 128
PASSES = 2


class LinearMeter:
    def __init__(self, base):
        self.base = base
        self.lines = 0

    def values(self, lines, cue):
        self.lines += len(lines)
        return self.base.values(lines, cue)


def reset():
    for cache in [local, bio, article, title]:
        cache.cache_clear()


def present(row):
    return dict(question=row["question"], context=row["context"], supporting_facts=[])


def population(release, split="dev", amount=SIZE):
    read = rows if release == "apr" else december
    seen = {}
    for i, example in enumerate(read("dev" if split == "dev" else "train")):
        key = content_id(example["question"])
        if split != "dev" and int(key, 16) % 100 >= 5:
            continue
        seen.setdefault(key, (i, present(example)))
        if split != "dev" and len(seen) == amount:
            break
    return [seen[k] for k in sorted(seen)[:amount]]


def serve(reader, panel, rule):
    answers = []
    for group in batched(panel, BATCH):
        stripped = [separated(x)[0] for _, x in group]
        answers.extend(reader.serve(stripped, **rule.request()))
    output = [orjson.dumps(sorted(got)) for got, _ in answers]
    return output, answers


def timed(reader, panel, rule):
    reset()
    before = reader.linear.lines
    start = perf_counter()
    strings, replies = serve(reader, panel, rule)
    elapsed = perf_counter() - start
    counters = {k: sum(v[k] for _, v in replies) for k in replies[0][1]}
    work = dict(
        time=elapsed,
        size=sum(map(len, strings)),
        linear_all=reader.linear.lines - before,
        **counters,
    )
    return work, [hashlib.sha256(s).hexdigest() for s in strings]


def cold_cost(release, methods, warm):
    rows = []
    for name in TIMED:
        a = methods[name]
        gc.collect()
        model, cost = load(release, route=a.route, policy=a.policy, mode=a.mode, history=a.history)
        # A direct reader has no pending transitions. The empty batch dispatcher
        # still looks up a handle before returning without touching a model.
        model.learned.setdefault("link", None)
        _, pairs = serve(model, warm, a)
        if len(pairs) != len(warm):
            raise ValueError("Incomplete setup run")
        rows.append(dict(method=name, **cost))
        del model
        reset()
    return rows


def main(release, split="dev"):
    pilot = split != "dev"
    amount = 384 if pilot else SIZE
    folder = HOME / "billing" / (split + "-" + release)
    folder.mkdir(exist_ok=True, parents=True)
    data = population(release, split, amount)
    positions = [i for i, _ in data]
    if not pilot:
        with np.load(HOME / f"predicted-{release}.npz") as f:
            expected = {k: f[k][positions].tolist() for k in TIMED}
        with np.load(RESULTS / f"twowiki_{release}_metrics.npz") as f:
            metrics = {k: f[k][positions] for k in f.files if k.startswith("score/")}
    methods = arms(release)
    warm = [
        (
            i,
            dict(
                question=q.question,
                context=list(zip(q.titles, q.sentences, strict=True)),
                supporting_facts=[],
            ),
        )
        for i, (q, _) in enumerate(tasks("fit", 4, release))
    ]
    setup = cold_cost(release, methods, warm)
    weights = {s["method"]: s["load"] for s in setup}
    reader, _ = load(release, complete=True)
    reader.linear = LinearMeter(reader.linear)
    history = []
    passes = 1 if pilot else PASSES
    for block, samples in enumerate(batched(data, BLOCK)):
        head = block * BLOCK
        methods_here = list(TIMED)
        random.Random(116799 + block).shuffle(methods_here)
        for rep in range(passes):
            order = methods_here if rep == 0 else list(reversed(methods_here))
            path = folder / f"{block:03}-{rep}.json"
            if path.exists():
                known = orjson.loads(path.read_bytes())
                if [r["method"] for r in known] != order or any(
                    r["n"] != len(samples) or r["different"] != 0 for r in known
                ):
                    raise ValueError("Saved bill mismatch")
            else:
                known = []
                for i, key in enumerate(order):
                    record, posted = timed(reader, samples, methods[key])
                    mismatch = (
                        0
                        if pilot
                        else sum(
                            x != y
                            for x, y in zip(
                                posted, expected[key][head : head + len(samples)], strict=True
                            )
                        )
                    )
                    if mismatch:
                        raise ValueError((release, key, block, rep, mismatch))
                    known.append(
                        dict(
                            method=key,
                            block=block,
                            repeat=rep,
                            nth=i,
                            n=len(samples),
                            different=mismatch,
                            **record,
                        )
                    )
                tmp = path.with_suffix(".temporary")
                tmp.write_bytes(orjson.dumps(known))
                tmp.replace(path)
            history.extend(known)
            print(
                release,
                block,
                rep,
                head + len(samples),
                round(sum(r["time"] for r in known), 3),
                flush=True,
            )
    df = pd.DataFrame(history)
    output = []
    for k in TIMED:
        z = df[df.method == k]
        seconds = z.time.sum() / passes
        if z.n.sum() != len(data) * passes:
            raise ValueError("Incomplete timing panel")
        record = dict(
            method=k,
            n=len(data),
            repeats=passes,
            seconds=seconds,
            with_load=weights[k] + seconds,
            per_ms=1000 * seconds / len(data),
            per_query=seconds / len(data),
            **{
                name: z[name].sum() / passes
                for name in [
                    "title_matrix",
                    "edges",
                    "full_graph",
                    "selected",
                    "lines",
                    "linear",
                    "linear_all",
                    "reviewed",
                    "reviewed_items",
                    "calls",
                    "charges",
                    "full_charges",
                    "history",
                    "size",
                ]
            },
        )
        if not pilot:
            for field in ("em", "f1", "title", "words"):
                record[field] = metrics[f"score/{k}/{field}"].mean()
        output.append(record)
    table = pd.DataFrame(output)
    print(
        table[["method", "n", "seconds", "with_load", "reviewed"]].round(4).to_string(index=False)
    )
    base = f"twowiki_live_{release}" + ("_pilot" if pilot else "")
    write(base, output)
    write(base + "_setup", setup)
    write(base + "_blocks", history)
    if not pilot:
        with (HOME / f"live-positions-{release}.zlib").open("wb") as file:
            file.write(zlib.compress(orjson.dumps(positions)))


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "pilot":
            main("apr", "probe")
        elif job in ("apr", "dec"):
            main(job)
        else:
            raise ValueError(job)

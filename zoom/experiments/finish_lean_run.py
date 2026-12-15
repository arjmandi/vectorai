"""Apply the released sentence filter to exactly the selected 1,536-word catalog."""

import argparse
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, key
from src.finish_lean import Compressor, batches
from src.finish_segments import Paragraph

from .common import write
from .finish_fetch import HOME, fetch
from .finish_read import TEST
from .finish_roster import catalog, names

BASE = CACHE / "finish"
BLOCK = 32


def address(j):
    return BASE / f"lean-{j}.npz"


def signature(x, i, docs):
    return key("\0".join([x["questions"][i], *(x["docs"][k] for k in docs)]))


def evaluate(reader, x, work, name, batch):
    start = clock()
    texts = {k: Paragraph.from_text(x["docs"][k]) for i, levels in work for k in levels[-1]}
    bank = []
    offsets = {}
    for k, item in texts.items():
        group = list(item.content)
        group[0] = name + "\n" + group[0]
        offsets[k] = slice(len(bank), len(bank) + len(group))
        bank.extend(group)
    q = reader.tokens([x["questions"][i] for i, _ in work])
    doc = reader.tokens(bank)
    asks = [
        reader.inputs(u, doc[offsets[k]])
        for u, (_, levels) in zip(q, work, strict=True)
        for k in levels[-1]
    ]
    prepare = clock() - start
    n = len(asks)
    result = [None] * n
    before = clock()
    total = 0
    sizes = [len(v.tokens) for v in asks]
    for group in batches(sizes, batch):
        answer, padded = reader.evaluate([asks[a] for a in group])
        total += padded
        for a, val in zip(group, answer, strict=True):
            result[a] = val
    after = clock()
    cache = {}
    pos = 0
    words = selected = count = 0
    for i, levels in work:
        length = len(levels[-1])
        values = np.concatenate(result[pos : pos + length]) if length else np.empty((0, 2), "f")
        size = np.array([v for k in levels[-1] for v in texts[k].words])
        assert len(values) == len(size)
        choice = values.argmax(1).astype(bool)
        words += size.sum()
        selected += size[choice].sum()
        count += choice.sum()
        cache[f"values_{i}"] = values
        cache[f"digest_{i}"] = signature(x, i, levels[-1])
        pos += length
    assert pos == n
    end = clock()
    meta = dict(
        n=len(work),
        calls=n,
        unique=len(texts),
        source=words,
        shown=selected,
        sentences=sum(a.count for a in asks),
        keep=count,
        cut=sum(a.cut for a in asks),
        tokens=sum(sizes),
        padded=total,
        prepare=prepare,
        compute=after - before,
        seconds=end - start,
    )
    return cache, meta


def run(stage, threads, batch):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    fetch()
    t = clock()
    reader = Compressor(HOME)
    setup = clock() - t
    table = names()
    records = []
    for j in [16] if stage == "pilot" else TEST:
        x, rows = catalog(j)
        dst = address(j)
        snapshots = []
        for i in range(0, len(rows), BLOCK):
            filename = BASE / f"lean-{j}-{i}.npz"
            data, meta = evaluate(reader, x, rows[i : i + BLOCK], table[j], batch)
            out = dict(book=j, at=i, setup=setup, batch=batch, threads=threads, **meta)
            records.append(out)
            snapshots.append(data)
            print(
                j,
                i,
                meta["calls"],
                meta["tokens"],
                meta["shown"],
                round(meta["seconds"], 3),
                flush=True,
            )
            np.savez_compressed(filename, **data)
            write("finish_lean_" + stage, records)
        np.savez_compressed(dst, **{k: v for bag in snapshots for k, v in bag.items()})
    print("seconds", sum(r["seconds"] for r in records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "test"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=12)
    run(**vars(p.parse_args()))

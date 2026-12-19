"""CPU-only second bank of document vectors and shorter query views."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from src.fragments import quantize, windows

from .literary_bert import CACHE, PREFIX, RESULTS, Encoder

BASE = CACHE / "hop" / "volumes"
ROOT = BASE / "fragments"


def path(j):
    return ROOT / f"stage-{j}.npz"


def one(net, j, rows, batch=64):
    start = time.perf_counter()
    ptr, ends, sub = windows(rows["docs"])
    start_encode = time.perf_counter()
    mat = []
    length = []
    for h in range(0, len(sub), 4096):
        x, lens = net.embed(sub[h : h + 4096], 128, batch)
        mat.append(x)
        length.append(lens)
    encoded = time.perf_counter()
    code, scale, radius = quantize(np.vstack(mat))
    count = np.concatenate(length)
    finish = time.perf_counter()
    ref, positions, frag = windows(rows["questions"], True)
    stamp = time.perf_counter()
    q, ql = net.embed([PREFIX + t for t in frag], 128, 32)
    stop = time.perf_counter()
    stats = dict(
        book=j,
        docs=len(rows["docs"]),
        questions=len(rows["questions"]),
        groups=len(sub),
        fragments=len(frag),
        words=int(ends[ptr[1:] - 1, 1].sum()),
        tokens=int(count.sum()),
        question_tokens=int(ql.sum()),
        limited=int((count == 128).sum()),
        limited_question=int((ql == 128).sum()),
        split=start_encode - start,
        doc=encoded - start_encode,
        pack=finish - encoded,
        write=finish - start,
        breakup=stamp - finish,
        query=stop - finish,
        max_error=float(radius.max()),
        avg_error=float(radius.astype("d").mean()),
        store=sum(t.nbytes for t in (ptr, ends, code, scale, radius)),
    )
    tmp = path(j).with_suffix(".part")
    with tmp.open("wb") as w:
        np.savez(
            w,
            ptr=ptr,
            ends=ends,
            ref=ref,
            positions=positions,
            code=code,
            scale=scale,
            radius=radius,
            q=q,
            meta=json.dumps(stats),
        )
    tmp.replace(path(j))
    return stats


def run(count, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    t = time.perf_counter()
    net = Encoder()
    print("ready", time.perf_counter() - t, flush=True)
    log = []
    for j in range(count):
        if not path(j).exists():
            doc = json.loads((BASE / f"source-{j}.json").read_bytes())
            stats = one(net, j, doc)
        else:
            with np.load(path(j)) as f:
                stats = json.loads(str(f["meta"]))
        log.append(stats)
        print(
            j,
            stats["groups"],
            stats["fragments"],
            round(stats["write"], 2),
            round(time.perf_counter() - t, 2),
            flush=True,
        )
        if count == 44:
            with (RESULTS / "fragment_write.csv").open("w") as file:
                w = csv.DictWriter(file, fieldnames=log[0])
                w.writeheader()
                w.writerows(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=44)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    run(a.count, a.threads)

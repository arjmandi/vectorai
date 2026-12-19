"""Reproduce the external Span NLI BERT and compare with its archived development predictions."""

import csv
import json
import sys
import time

import numpy as np
import torch

from src.clause_bert import DIR, Combine, Public, prepare
from src.clause_data import CACHE, CLASSES, RESULTS, raw, read
from src.clause_metric import evaluate


def archive(book):
    assert book.name == "dev"
    x = {
        d["id"]: d["annotation_sets"][0]["annotations"]
        for d in json.loads((DIR / "result.json").read_bytes())
    }
    assert sorted(x) == sorted(book.identifiers)
    s = np.empty((book.ptr[-1], len(book.keys)))
    y = np.empty((len(book), len(book.keys), 3))
    for i, d in enumerate(book.identifiers):
        for j, k in enumerate(book.keys):
            a = x[d][k]
            s[book.rows[i], j] = a["span_probs"]
            y[i, j] = [a["class_probs"][v] for v in CLASSES]
    return s, y


def run(stage):
    smoke = stage == "smoke"
    name = "dev" if smoke else stage
    if name not in ("dev", "test"):
        raise ValueError("Unknown fold")
    book = read(name)
    truth = book.marks() if name == "dev" else None
    if name == "dev":
        sf, yf = archive(book)
        print("archive", evaluate(book, truth, sf, yf.argmax(-1)), flush=True)
    data = raw(name)["documents"]
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    net = Public()
    t1 = time.perf_counter()
    steps = prepare(data, book.keys, book.claims, limit=9 if smoke else None)
    if smoke:
        steps = steps[:12]
    out = Combine(len(book), book.ptr[-1])
    t2 = time.perf_counter()
    print("prepared", name, len(steps), net.count, round(t1 - t0, 3), round(t2 - t1, 3), flush=True)
    for k in range(0, len(steps), 4):
        b = steps[k : k + 4]
        out.add(b, *net(b))
        if k % 128 == 0:
            print("read", name, k, len(steps), round(time.perf_counter() - t2, 3), flush=True)
    s, y = out.finish(not smoke)
    t3 = time.perf_counter()
    print("elapsed", round(t3 - t2, 3), flush=True)
    if name == "dev":
        diff = np.abs(s - sf)[out.mass > 0]
        dd = np.abs(y - yf)[out.w > 0]
        flip = int(np.count_nonzero((y.argmax(-1) != yf.argmax(-1)) & (out.w > 0)))
        verify = dict(
            span_max=diff.max(),
            span_med=np.median(diff),
            span_off=np.sum(diff > 1e-4),
            class_max=dd.max(),
            class_med=np.median(dd),
            class_off=np.sum(dd > 1e-4),
            labels=flip,
        )
        print("check", verify, flush=True)
    if smoke:
        return
    row = dict(
        split=name,
        parameters=net.count,
        windows=len(steps),
        pairs=len(book) * len(book.keys),
        tokens=sum(len(r.ids) for r in steps),
        padded=len(steps) * 512,
        setup_s=t1 - t0,
        encode_s=t2 - t1,
        inference_s=t3 - t2,
    )
    if name == "dev":
        row.update(verify)
    np.savez(
        CACHE / f"external-{name}.npz",
        score=s,
        probs=y,
        lengths=np.array([(r.doc, r.topic, len(r.ids)) for r in steps], np.int32),
    )
    with open(RESULTS / f"clause_public_{name}.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    if name == "dev":
        print("computed", evaluate(book, truth, s, y.argmax(-1)), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

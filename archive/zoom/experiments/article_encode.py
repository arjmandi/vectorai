"""One query-independent encoding of a title and all sentences via the reference BGE weights."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from .literary_bert import CACHE, RESULTS, Encoder

PARTS = [
    "reading_fit1",
    "reading_fit2",
    "reading_fit3",
    "article_rank1",
    "article_rank2",
    "article_select1",
    "article_select2",
    "article_unseen",
    "article_outside",
    "article_transfer",
]


def run(net, name, step=12):
    path = CACHE / "article"
    path.mkdir(exist_ok=True)
    records = json.loads((CACHE / f"sci-{name}.json").read_bytes())
    totals = []
    for a in range(0, len(records), step):
        batch = records[a : a + step]
        file = path / f"{name}_{a}.npz"
        idx = np.array([r["id"] for r in batch])
        if not file.exists():
            now = time.perf_counter()
            strings = []
            boundaries = [0]
            for r in batch:
                strings.append(r["title"])
                strings.extend(r["sentences"])
                boundaries.append(len(strings))
            y, m = net.embed(strings, 96, batch=64)
            assert np.isfinite(y).all()
            tmp = file.with_suffix(".temporary.npz")
            np.savez(
                tmp,
                ids=idx,
                start=boundaries,
                lengths=m,
                x=y.astype("f2"),
                setup=time.perf_counter() - now,
            )
            tmp.replace(file)
        with np.load(file) as f:
            assert np.array_equal(f["ids"], idx)
            length = f["lengths"]
            totals.append(
                dict(
                    split=name,
                    offset=a,
                    n=len(idx),
                    sentences=len(length) - len(idx),
                    tokens=length.sum(),
                    at_limit=(length >= 96).sum(),
                    cost=float(f["setup"]),
                    bytes=768 * len(length),
                )
            )
        if not a % 96 or a + step >= len(records):
            print(
                name,
                a + len(idx),
                len(records),
                round(sum(z["cost"] for z in totals), 1),
                flush=True,
            )
            with (RESULTS / f"encode_{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=totals[0].keys())
                writer.writeheader()
                writer.writerows(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("parts", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model = Encoder()
    for part in args.parts or PARTS:
        run(model, part)

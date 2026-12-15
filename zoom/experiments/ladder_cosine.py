"""Independent frozen MiniLM semantics with chunking and reuse of identical input text."""

import argparse
import json
import time

import numpy as np
import torch

from .article_cosine import CACHE, Independent, save

PARTS = ["ladder_iclr", "ladder_neurips", "ladder_extra", "ladder_icml", "ladder_emnlp"]


def measure(net, part):
    data = json.loads((CACHE / "ladder" / f"text-{part}.json").read_bytes())
    rows = []
    work = []
    start = time.perf_counter()
    for lo in range(0, len(data), 16):
        block = data[lo : lo + 16]
        index = {}

        def locate(group, index=index):
            return [index.setdefault(s, len(index)) for s in group]

        pairs = []
        for item in block:
            gold = locate(item["targets"])
            for name, texts in item["texts"].items():
                pairs.append((item["id"], name, gold, locate(texts)))
        vectors, pads = net.embed(list(index))
        for identifier, method, a, b in pairs:
            s = np.sum(vectors[a] * vectors[b], axis=1)
            rows.append(
                dict(
                    part=part,
                    id=identifier,
                    method=method,
                    macro=float(np.mean(s)),
                    short=float(s[0]),
                    medium=float(s[1]),
                    long=float(s[2]),
                )
            )
        work.append(
            dict(
                part=part,
                begin=lo,
                n=len(block),
                views=3 * len(pairs),
                strings=len(index),
                additional=pads,
                elapsed=time.perf_counter() - start,
            )
        )
        if lo % 80 == 0:
            print(part, lo, len(index), pads, round(time.perf_counter() - start, 1), flush=True)
    name = part.removeprefix("ladder_")
    save("ladder_cosine_" + name, rows)
    save("ladder_cosine_" + name + "_work", work)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model = Independent()
    for which in a.parts:
        measure(model, which)
